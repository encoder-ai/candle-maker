//! Overlapping samples share a rolling block or an immutable cache of parsed rows.
mod columns;
mod records;
mod times;

use crate::{axis::TimeLabels, renderer, to_python_error};
use chrono::NaiveDateTime;
use columns::{Columns, ForecastSpec};
use numpy::{
    ndarray::{Array3, Array4},
    IntoPyArray, PyArray3, PyArray4, PyReadwriteArray3, PyReadwriteArray4,
};
use pyo3::{
    exceptions::{PyMemoryError, PyValueError},
    prelude::*,
};
use records::Records;
use std::fs::File;
use std::io::{self, BufReader, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

// Logical data row, byte offset, and physical lines consumed. Keep just one
// checkpoint per block during split planning and only three after planning.
type Checkpoint = (usize, u64, usize);
const BLOCK_ROWS: usize = 4096;

fn allocation_error(error: std::collections::TryReserveError) -> PyErr {
    PyMemoryError::new_err(error.to_string())
}

fn invalid(path: &Path, line: usize, message: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(format!("{}, line {line}: {message}", path.display()))
}

fn read_error(path: &Path, line: usize, error: io::Error) -> PyErr {
    if error.kind() == io::ErrorKind::InvalidData {
        invalid(path, line, error)
    } else {
        error.into()
    }
}

#[derive(Default)]
struct Rows {
    data: Vec<f64>,
    // Only needed when numeric selections differ from the chart order.
    prices: Vec<f64>,
    dates: Vec<NaiveDateTime>,
}

struct Input {
    reader: Records<BufReader<File>>,
    position: usize,
    awareness: Option<bool>,
    row_values: Vec<f64>,
    remaining: Option<usize>,
}

#[pyclass(module = "candle_maker._native")]
pub(super) struct CsvStream {
    path: PathBuf,
    // A live reader has exclusive access to its rolling rows. After loading
    // the whole partition we drop the file and share rows across iterators.
    input: Option<Input>,
    rows: Arc<Rows>,
    start: usize,
    columns: Columns,
    // Total rows required by one sample, including the forecast if present.
    size: usize,
    stride: usize,
    limit: usize,
    drop_last: bool,
    chart_columns: Vec<usize>,
    style: renderer::Style,
    count: usize,
}

impl CsvStream {
    // Return only the rows covered by this side of the forecast. Each chart
    // has its own bounds and price scale, even when the windows overlap.
    fn image_data(&self, future: bool) -> PyResult<(&[f64], usize, usize)> {
        if self.columns.ohlc.is_none() && self.columns.lines.is_empty() {
            return Err(PyValueError::new_err("expected an image stream"));
        }
        let horizon = self.columns.forecast.as_ref().map_or(0, |f| f.horizon);
        let lookback = self.size - horizon;
        if future && horizon == 0 {
            return Err(PyValueError::new_err("horizon images require a forecast"));
        }
        let (start, candles) = if future {
            (lookback, horizon)
        } else {
            (0, lookback)
        };
        let prices = if !self.chart_columns.is_empty() {
            &self.rows.prices
        } else {
            &self.rows.data
        };
        if self.count == 0 {
            return Ok((&[], 0, candles));
        }
        let start = self.start + start;
        let end = start + (self.count - 1) * self.step() + candles;
        let channels = self.style.channels();
        Ok((&prices[start * channels..end * channels], start, candles))
    }

    fn step(&self) -> usize {
        self.stride.min(self.size)
    }

    fn read_rows_batch(&mut self, consumed: usize) -> PyResult<()> {
        // Keep only the tail shared with the next batch.
        let width = self.columns.width();
        let rows = Arc::get_mut(&mut self.rows).expect("reader owns its rows");
        rows.data.drain(..consumed * width);
        rows.prices.drain(..consumed * self.chart_columns.len());
        if !rows.dates.is_empty() {
            rows.dates.drain(..consumed);
        }
        self.read_rows(self.limit * width)
    }

    fn read_rows(&mut self, max_values: usize) -> PyResult<()> {
        let input = self.input.as_mut().expect("reading requires a CSV reader");
        let rows = Arc::get_mut(&mut self.rows).expect("reader owns its rows");
        let width = self.columns.width();
        // Validate stride gaps as usual but never store them.
        while input.remaining != Some(0) && rows.data.len() < max_values {
            let row = match input.reader.read() {
                Ok(Some(row)) => row,
                Ok(None) => {
                    if input.remaining.is_some() {
                        return Err(PyValueError::new_err("CSV ended before the split boundary"));
                    }
                    break;
                }
                Err(error) => return Err(read_error(&self.path, input.reader.line, error)),
            };
            if let Some(remaining) = &mut input.remaining {
                *remaining -= 1;
            }
            self.columns
                .read(&row, &mut input.row_values)
                .map_err(|message| invalid(&self.path, row.line, message))?;
            let timestamp = self
                .columns
                .time
                .map(|col| {
                    times::parse(row.field(col), &mut input.awareness)
                        .map_err(|error| invalid(&self.path, row.line, error))
                })
                .transpose()?;
            let keep = input.position < self.size;
            input.position = (input.position + 1) % self.stride;
            if keep {
                rows.data.try_reserve(width).map_err(allocation_error)?;
                rows.data.extend_from_slice(&input.row_values);
                if !self.chart_columns.is_empty() {
                    rows.prices
                        .try_reserve(self.chart_columns.len())
                        .map_err(allocation_error)?;
                    rows.prices
                        .extend(self.chart_columns.iter().map(|&i| input.row_values[i]));
                }
                if let Some(value) = timestamp.filter(|_| {
                    self.style.time_based()
                        && (self.columns.ohlc.is_some() || !self.columns.lines.is_empty())
                }) {
                    rows.dates.try_reserve(1).map_err(allocation_error)?;
                    rows.dates.push(value);
                }
            }
        }
        Ok(())
    }

    fn labels(
        &self,
        width: usize,
        use_axis: bool,
        start: usize,
        candles: usize,
    ) -> Option<TimeLabels> {
        (use_axis && self.columns.time.is_some() && self.style.time_based()).then(|| {
            self.rows.dates[start..]
                .windows(candles)
                .step_by(self.step())
                .take(self.count)
                .map(|dates| Some(times::ticks(dates, width)))
                .collect()
        })
    }

    fn options<'a>(
        &'a self,
        use_axis: bool,
        labels: &'a Option<TimeLabels>,
    ) -> renderer::RenderOptions<'a> {
        renderer::RenderOptions {
            use_axis,
            time_labels: labels.as_deref(),
            window_stride: Some(self.step()),
            paired_images: false,
            style: Some(&self.style),
        }
    }
}

#[pymethods]
impl CsvStream {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (path, window_size, batch_size, stride, drop_last, time_column=None, forecast=None, images=false, chart=None, line_columns=None))]
    fn new(
        path: PathBuf,
        window_size: usize,
        batch_size: usize,
        stride: usize,
        drop_last: bool,
        time_column: Option<String>,
        forecast: Option<ForecastSpec>,
        images: bool,
        chart: Option<renderer::ChartSpec>,
        line_columns: Option<Vec<String>>,
    ) -> PyResult<Self> {
        if window_size == 0 || batch_size == 0 || stride == 0 {
            return Err(PyValueError::new_err(
                "window_size, batch_size and stride must be positive",
            ));
        }
        let size = window_size
            .checked_add(forecast.as_ref().map_or(0, |f| f.0))
            .ok_or_else(|| PyValueError::new_err("lookback plus horizon is too large"))?;
        let limit = (batch_size - 1)
            .checked_mul(stride.min(size))
            .and_then(|n| n.checked_add(size))
            .ok_or_else(|| PyValueError::new_err("CSV window dimensions are too large"))?;
        let mut reader = Records::new(BufReader::with_capacity(64 * 1024, File::open(&path)?))?;
        let lines = chart
            .as_ref()
            .is_some_and(|spec| spec.0 == "line")
            .then(|| line_columns.unwrap_or_default());
        let columns = match reader.read() {
            Ok(Some(header)) => {
                Columns::new(&header, time_column.as_deref(), forecast, images, lines)
                    .map_err(|message| invalid(&path, header.line, message))?
            }
            Ok(None) => return Err(invalid(&path, reader.line, "missing CSV header")),
            Err(error) => return Err(read_error(&path, reader.line, error)),
        };
        if limit > isize::MAX as usize / size_of::<f64>() / columns.width() {
            return Err(PyValueError::new_err("CSV window dimensions are too large"));
        }
        let style = renderer::Style::new(chart, columns.lines.len())?;
        let mut chart_columns = columns
            .ohlc
            .map_or_else(|| columns.lines.clone(), |order| order.to_vec());
        if chart_columns.iter().copied().eq(0..columns.width()) {
            chart_columns.clear();
        }
        Ok(Self {
            path,
            input: Some(Input {
                reader,
                row_values: vec![0.0; columns.width()],
                position: 0,
                awareness: None,
                remaining: None,
            }),
            rows: Arc::default(),
            start: 0,
            chart_columns,
            style,
            columns,
            size,
            stride,
            limit,
            drop_last,
            count: 0,
        })
    }

    /// Build a complete snapshot before publishing it. No reader or writable
    /// output array is retained by the cache.
    fn cache_rows(&mut self, py: Python<'_>) -> PyResult<()> {
        if self.input.is_none() || !self.rows.data.is_empty() {
            return Err(PyValueError::new_err("expected a fresh CSV reader"));
        }
        py.detach(|| -> PyResult<()> {
            self.read_rows(usize::MAX)?;
            let rows = Arc::get_mut(&mut self.rows).expect("reader owns its rows");
            rows.data.shrink_to_fit();
            rows.prices.shrink_to_fit();
            rows.dates.shrink_to_fit();
            Ok(())
        })?;
        self.input = None;
        Ok(())
    }

    fn cached_iter(&self) -> PyResult<Self> {
        if self.input.is_some() {
            return Err(PyValueError::new_err("expected cached rows"));
        }
        Ok(Self {
            path: self.path.clone(),
            input: None,
            rows: Arc::clone(&self.rows),
            start: 0,
            columns: self.columns.clone(),
            size: self.size,
            stride: self.stride,
            limit: self.limit,
            drop_last: self.drop_last,
            chart_columns: self.chart_columns.clone(),
            style: self.style.clone(),
            count: 0,
        })
    }

    fn cache_nbytes(&self) -> usize {
        (self.rows.data.capacity() + self.rows.prices.capacity()) * size_of::<f64>()
            + self.rows.dates.capacity() * size_of::<NaiveDateTime>()
    }

    fn advance(&mut self, py: Python<'_>) -> PyResult<usize> {
        let step = self.step();
        let consumed = self.count * step;
        self.count = 0;
        let width = self.columns.width();
        if self.input.is_some() {
            py.detach(|| self.read_rows_batch(consumed))?;
        } else {
            self.start += consumed;
        }
        let available = (self.rows.data.len() / width - self.start).min(self.limit);
        if available >= self.size && (!self.drop_last || available == self.limit) {
            self.count = (available - self.size) / step + 1;
        }
        Ok(self.count)
    }

    /// Scan a dedicated stream once. Do not fit, aggregate, or even parse
    /// numeric values from held-out partitions while planning the splits.
    fn split_index(&mut self, py: Python<'_>) -> PyResult<(usize, Vec<Checkpoint>)> {
        py.detach(|| {
            let input = self
                .input
                .as_mut()
                .ok_or_else(|| PyValueError::new_err("expected a CSV reader"))?;
            let mut rows = 0;
            let mut checkpoints = vec![(0, input.reader.offset, input.reader.line)];
            let mut previous = None;
            let mut awareness = None;
            while input.remaining != Some(rows) {
                let row = match input.reader.read() {
                    Ok(Some(row)) => row,
                    Ok(None) => break,
                    Err(error) => return Err(read_error(&self.path, input.reader.line, error)),
                };
                self.columns
                    .check_width(&row)
                    .map_err(|e| invalid(&self.path, row.line, e))?;
                if let Some(col) = self.columns.time {
                    let value = times::parse(row.field(col), &mut awareness)
                        .map_err(|e| invalid(&self.path, row.line, e))?;
                    if previous.is_some_and(|last| value <= last) {
                        return Err(invalid(
                            &self.path,
                            row.line,
                            "splitting requires strictly increasing timestamps",
                        ));
                    }
                    previous = Some(value);
                }
                rows += 1;
                if rows % BLOCK_ROWS == 0 {
                    checkpoints.push((rows, input.reader.offset, input.reader.line));
                }
            }
            Ok((rows, checkpoints))
        })
    }

    /// Position a freshly opened iterator without reading earlier partitions
    /// into its rolling window. Count logical records, including stride gaps.
    fn select_rows(
        &mut self,
        py: Python<'_>,
        offset: u64,
        line: usize,
        skip: usize,
        count: usize,
    ) -> PyResult<()> {
        let input = self
            .input
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("expected a CSV reader"))?;
        if !self.rows.data.is_empty() || self.count != 0 || skip >= BLOCK_ROWS {
            return Err(PyValueError::new_err(
                "expected a fresh stream and valid checkpoint",
            ));
        }
        py.detach(|| {
            if offset != input.reader.offset {
                let mut file = File::open(&self.path)?;
                file.seek(SeekFrom::Start(offset))?;
                input.reader = Records::at(BufReader::with_capacity(64 * 1024, file), offset, line);
            }
            for _ in 0..skip {
                match input.reader.read() {
                    Ok(Some(_)) => (),
                    Ok(None) => {
                        return Err(PyValueError::new_err("CSV ended before the split boundary"))
                    }
                    Err(error) => return Err(read_error(&self.path, input.reader.line, error)),
                }
            }
            input.remaining = Some(count);
            Ok(())
        })
    }

    fn forecast_columns(&self) -> PyResult<(Vec<String>, Vec<String>)> {
        let forecast = self
            .columns
            .forecast
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("expected output_type='ts'"))?;
        let names = &self.columns.names;
        Ok((
            names[..forecast.features].to_vec(),
            forecast.targets.iter().map(|&i| names[i].clone()).collect(),
        ))
    }

    #[pyo3(signature = (future=false))]
    fn ohlc<'py>(&self, py: Python<'py>, future: bool) -> PyResult<Bound<'py, PyArray3<f64>>> {
        if self.columns.ohlc.is_none() {
            return Err(PyValueError::new_err("expected an OHLC image stream"));
        }
        let (prices, _, candles) = self.image_data(future)?;
        let mut flat = Vec::new();
        let len = self
            .count
            .checked_mul(candles * 4)
            .ok_or_else(|| PyValueError::new_err("OHLC batch too large"))?;
        flat.try_reserve_exact(len)
            .map_err(|e| PyMemoryError::new_err(e.to_string()))?;
        for sample in prices
            .windows(candles * 4)
            .step_by(self.step() * 4)
            .take(self.count)
        {
            flat.extend_from_slice(sample);
        }
        let array = Array3::from_shape_vec((self.count, candles, 4), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(array.into_pyarray(py))
    }

    #[pyo3(signature = (x, y))]
    fn forecast_into(
        &self,
        mut x: Option<PyReadwriteArray3<'_, f64>>,
        mut y: Option<PyReadwriteArray3<'_, f64>>,
    ) -> PyResult<()> {
        let forecast = self
            .columns
            .forecast
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("expected output_type='ts'"))?;
        let lookback = self.size - forecast.horizon;
        for (out, shape) in [
            (x.as_ref(), (self.count, lookback, forecast.features)),
            (
                y.as_ref(),
                (self.count, forecast.horizon, forecast.targets.len()),
            ),
        ] {
            if out
                .is_some_and(|a| a.as_array().dim() != shape || !a.as_array().is_standard_layout())
            {
                return Err(PyValueError::new_err(
                    "expected contiguous X and y with matching batch, window and column sizes",
                ));
            }
        }
        let x = x
            .as_mut()
            .map(|a| a.as_slice_mut())
            .transpose()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let y = y
            .as_mut()
            .map(|a| a.as_slice_mut())
            .transpose()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        forecast.write(
            &self.rows.data[self.start * self.columns.width()..],
            self.columns.width(),
            self.step(),
            lookback,
            x,
            y,
        );
        Ok(())
    }

    #[pyo3(signature = (height, width, use_axis, future=false))]
    fn render<'py>(
        &self,
        py: Python<'py>,
        height: usize,
        width: usize,
        use_axis: bool,
        future: bool,
    ) -> PyResult<Bound<'py, PyArray4<u8>>> {
        let (prices, start, candles) = self.image_data(future)?;
        let pixels = py
            .detach(|| {
                let labels = self.labels(width, use_axis, start, candles);
                renderer::render(
                    prices,
                    self.count,
                    candles,
                    height,
                    width,
                    self.options(use_axis, &labels),
                )
            })
            .map_err(to_python_error)?;
        let array = Array4::from_shape_vec((self.count, height, width, 3), pixels)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(array.into_pyarray(py))
    }

    #[pyo3(signature = (out, use_axis, future=false, paired_images=false))]
    fn render_into(
        &self,
        mut out: PyReadwriteArray4<'_, u8>,
        use_axis: bool,
        future: bool,
        paired_images: bool,
    ) -> PyResult<()> {
        let (prices, start, candles) = self.image_data(future)?;
        let (batch, height, width, channels) = out.as_array().dim();
        if batch != self.count || channels != 3 || !out.as_array().is_standard_layout() {
            return Err(PyValueError::new_err(
                "expected contiguous output (B, H, W, 3)",
            ));
        }
        let pixels = out
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let labels = self.labels(width, use_axis, start, candles);
        renderer::render_into(
            prices,
            self.count,
            candles,
            height,
            width,
            pixels,
            renderer::RenderOptions {
                paired_images,
                ..self.options(use_axis, &labels)
            },
        )
        .map_err(to_python_error)
    }
}

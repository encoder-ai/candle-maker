//! One reader per iterator. A batch stores each source row only once.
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

// Logical data row, byte offset, and physical lines consumed. Keep just one
// checkpoint per block during split planning and only three after planning.
type Checkpoint = (usize, u64, usize);
const BLOCK_ROWS: usize = 4096;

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

#[pyclass(module = "candle_maker._native")]
pub(super) struct CsvStream {
    path: PathBuf,
    reader: Records<BufReader<File>>,
    columns: Columns,
    // Total rows required by one sample, including the forecast if present.
    size: usize,
    stride: usize,
    limit: usize,
    drop_last: bool,
    position: usize,
    awareness: Option<bool>,
    row_values: Vec<f64>,
    data: Vec<f64>,
    dates: Vec<NaiveDateTime>,
    count: usize,
    remaining: Option<usize>,
}

impl CsvStream {
    fn image_mode(&self) -> PyResult<()> {
        if self.columns.forecast.is_some() {
            return Err(PyValueError::new_err("expected an image stream"));
        }
        Ok(())
    }

    fn step(&self) -> usize {
        self.stride.min(self.size)
    }

    fn fill(&mut self) -> PyResult<usize> {
        let step = self.step();
        // Keep only the tail shared with the next batch. Gaps are validated
        // during reading but never stored, even for arbitrarily large strides.
        let consumed = self.count * step;
        self.count = 0;
        let width = self.columns.width();
        self.data.drain(..consumed * width);
        if !self.dates.is_empty() {
            self.dates.drain(..consumed);
        }
        while self.remaining != Some(0) && self.data.len() < self.limit * width {
            let row = match self.reader.read() {
                Ok(Some(row)) => row,
                Ok(None) => {
                    if self.remaining.is_some() {
                        return Err(PyValueError::new_err("CSV ended before the split boundary"));
                    }
                    break;
                }
                Err(error) => return Err(read_error(&self.path, self.reader.line, error)),
            };
            if let Some(remaining) = &mut self.remaining {
                *remaining -= 1;
            }
            self.columns
                .read(&row, &mut self.row_values)
                .map_err(|message| invalid(&self.path, row.line, message))?;
            let timestamp = self
                .columns
                .time
                .map(|col| {
                    times::parse(row.field(col), &mut self.awareness)
                        .map_err(|error| invalid(&self.path, row.line, error))
                })
                .transpose()?;
            let keep = self.position < self.size;
            self.position = (self.position + 1) % self.stride;
            if keep {
                self.data.extend_from_slice(&self.row_values);
                if let Some(value) = timestamp.filter(|_| self.columns.forecast.is_none()) {
                    self.dates.push(value);
                }
            }
        }
        let rows = self.data.len() / width;
        if rows < self.size || (self.drop_last && rows < self.limit) {
            return Ok(0);
        }
        self.count = (rows - self.size) / step + 1;
        let used = self.size + (self.count - 1) * step;
        self.data.truncate(used * width);
        self.dates.truncate(used);
        Ok(self.count)
    }

    fn labels(&self, width: usize, use_axis: bool) -> Option<TimeLabels> {
        (use_axis && self.columns.time.is_some()).then(|| {
            self.dates
                .windows(self.size)
                .step_by(self.step())
                .map(|dates| Some(times::ticks(dates, width)))
                .collect()
        })
    }

    fn options<'a>(
        &self,
        use_axis: bool,
        labels: &'a Option<TimeLabels>,
    ) -> renderer::RenderOptions<'a> {
        renderer::RenderOptions {
            use_axis,
            time_labels: labels.as_deref(),
            window_stride: Some(self.step()),
        }
    }
}

#[pymethods]
impl CsvStream {
    #[new]
    #[pyo3(signature = (path, window_size, batch_size, stride, drop_last, time_column=None, forecast=None))]
    fn new(
        path: PathBuf,
        window_size: usize,
        batch_size: usize,
        stride: usize,
        drop_last: bool,
        time_column: Option<String>,
        forecast: Option<ForecastSpec>,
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
        let columns = match reader.read() {
            Ok(Some(header)) => Columns::new(&header, time_column.as_deref(), forecast)
                .map_err(|message| invalid(&path, header.line, message))?,
            Ok(None) => return Err(invalid(&path, reader.line, "missing CSV header")),
            Err(error) => return Err(read_error(&path, reader.line, error)),
        };
        if limit > isize::MAX as usize / size_of::<f64>() / columns.width() {
            return Err(PyValueError::new_err("CSV window dimensions are too large"));
        }
        Ok(Self {
            path,
            reader,
            row_values: vec![0.0; columns.width()],
            columns,
            size,
            stride,
            limit,
            drop_last,
            position: 0,
            awareness: None,
            data: Vec::new(),
            dates: Vec::new(),
            count: 0,
            remaining: None,
        })
    }

    fn advance(&mut self, py: Python<'_>) -> PyResult<usize> {
        py.detach(|| self.fill())
    }

    /// Scan a dedicated stream once. Do not fit, aggregate, or even parse
    /// numeric values from held-out partitions while planning the splits.
    fn split_index(&mut self, py: Python<'_>) -> PyResult<(usize, Vec<Checkpoint>)> {
        py.detach(|| {
            let mut rows = 0;
            let mut checkpoints = vec![(0, self.reader.offset, self.reader.line)];
            let mut previous = None;
            let mut awareness = None;
            while self.remaining != Some(rows) {
                let row = match self.reader.read() {
                    Ok(Some(row)) => row,
                    Ok(None) => break,
                    Err(error) => return Err(read_error(&self.path, self.reader.line, error)),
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
                    checkpoints.push((rows, self.reader.offset, self.reader.line));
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
        if !self.data.is_empty() || self.count != 0 || skip >= BLOCK_ROWS {
            return Err(PyValueError::new_err(
                "expected a fresh stream and valid checkpoint",
            ));
        }
        py.detach(|| {
            if offset != self.reader.offset {
                let mut file = File::open(&self.path)?;
                file.seek(SeekFrom::Start(offset))?;
                self.reader = Records::at(BufReader::with_capacity(64 * 1024, file), offset, line);
            }
            for _ in 0..skip {
                match self.reader.read() {
                    Ok(Some(_)) => (),
                    Ok(None) => {
                        return Err(PyValueError::new_err("CSV ended before the split boundary"))
                    }
                    Err(error) => return Err(read_error(&self.path, self.reader.line, error)),
                }
            }
            self.remaining = Some(count);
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

    fn ohlc<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        self.image_mode()?;
        let mut flat = Vec::new();
        let len = self
            .count
            .checked_mul(self.size * 4)
            .ok_or_else(|| PyValueError::new_err("OHLC batch too large"))?;
        flat.try_reserve_exact(len)
            .map_err(|e| PyMemoryError::new_err(e.to_string()))?;
        for sample in self
            .data
            .windows(self.size * 4)
            .step_by(self.step() * 4)
            .take(self.count)
        {
            flat.extend_from_slice(sample);
        }
        let array = Array3::from_shape_vec((self.count, self.size, 4), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(array.into_pyarray(py))
    }

    fn forecast_into(
        &self,
        mut x: PyReadwriteArray3<'_, f64>,
        mut y: PyReadwriteArray3<'_, f64>,
    ) -> PyResult<()> {
        let forecast = self
            .columns
            .forecast
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("expected output_type='ts'"))?;
        let lookback = self.size - forecast.horizon;
        if x.as_array().dim() != (self.count, lookback, forecast.features)
            || y.as_array().dim() != (self.count, forecast.horizon, forecast.targets.len())
            || !x.as_array().is_standard_layout()
            || !y.as_array().is_standard_layout()
        {
            return Err(PyValueError::new_err(
                "expected contiguous X and y with matching batch, window and column sizes",
            ));
        }
        let x = x
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let y = y
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        forecast.write(
            &self.data,
            self.columns.width(),
            self.step(),
            lookback,
            x,
            y,
        );
        Ok(())
    }

    fn render<'py>(
        &self,
        py: Python<'py>,
        height: usize,
        width: usize,
        use_axis: bool,
    ) -> PyResult<Bound<'py, PyArray4<u8>>> {
        self.image_mode()?;
        let pixels = py
            .detach(|| {
                let labels = self.labels(width, use_axis);
                renderer::render(
                    &self.data,
                    self.count,
                    self.size,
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

    fn render_into(&self, mut out: PyReadwriteArray4<'_, u8>, use_axis: bool) -> PyResult<()> {
        self.image_mode()?;
        let (batch, height, width, channels) = out.as_array().dim();
        if batch != self.count || channels != 3 || !out.as_array().is_standard_layout() {
            return Err(PyValueError::new_err(
                "expected contiguous output (B, H, W, 3)",
            ));
        }
        let pixels = out
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let labels = self.labels(width, use_axis);
        renderer::render_into(
            &self.data,
            self.count,
            self.size,
            height,
            width,
            pixels,
            self.options(use_axis, &labels),
        )
        .map_err(to_python_error)
    }
}

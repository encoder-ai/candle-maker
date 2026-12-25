//! One reader per iterator. A batch stores each source row only once.
mod records;
mod times;

use crate::{axis::TimeLabels, renderer, to_python_error};
use chrono::NaiveDateTime;
use numpy::{
    ndarray::{Array3, Array4},
    IntoPyArray, PyArray3, PyArray4, PyReadwriteArray4,
};
use pyo3::{
    exceptions::{PyMemoryError, PyValueError},
    prelude::*,
};
use records::{Record, Records};
use std::fs::File;
use std::io::{self, BufReader};
use std::path::{Path, PathBuf};

struct Columns {
    count: usize,
    prices: [usize; 4],
    time: Option<usize>,
}

impl Columns {
    fn new(header: &Record<'_>, time_column: Option<&str>) -> Result<Self, String> {
        let find = |name: &str| {
            let key = name.trim().to_lowercase();
            let mut matches =
                (0..header.len()).filter(|&i| header.field(i).trim().to_lowercase() == key);
            match (matches.next(), matches.next()) {
                (Some(i), None) => Ok(i),
                _ => Err(format!(
                    "CSV header must contain exactly one '{name}' column"
                )),
            }
        };
        Ok(Self {
            count: header.len(),
            prices: [find("open")?, find("high")?, find("low")?, find("close")?],
            time: time_column.map(find).transpose()?,
        })
    }

    fn prices(&self, row: &Record<'_>) -> Result<[f64; 4], String> {
        if row.len() != self.count {
            return Err(format!(
                "expected {} fields, found {}",
                self.count,
                row.len()
            ));
        }
        let mut values = [0.0_f64; 4];
        for (price, col) in values.iter_mut().zip(self.prices) {
            *price = row
                .field(col)
                .trim()
                .parse()
                .map_err(|_| format!("invalid price in column {}", col + 1))?;
        }
        let [open, high, low, close] = values;
        if !(low.is_finite()
            && high.is_finite()
            && low <= open
            && open <= high
            && low <= close
            && close <= high)
        {
            return Err(
                "invalid OHLC: expected finite prices and low <= open/close <= high".into(),
            );
        }
        Ok(values)
    }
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

#[pyclass(module = "candle_maker._native")]
pub(super) struct CsvStream {
    path: PathBuf,
    reader: Records<BufReader<File>>,
    columns: Columns,
    size: usize,
    stride: usize,
    limit: usize,
    drop_last: bool,
    position: usize,
    awareness: Option<bool>,
    data: Vec<f64>,
    dates: Vec<NaiveDateTime>,
    count: usize,
}

impl CsvStream {
    fn step(&self) -> usize {
        self.stride.min(self.size)
    }

    fn fill(&mut self) -> PyResult<usize> {
        let step = self.step();
        // Keep only the tail shared with the next batch. Gaps are validated
        // during reading but never stored, even for arbitrarily large strides.
        let consumed = self.count * step;
        self.count = 0;
        self.data.drain(..consumed * 4);
        if self.columns.time.is_some() {
            self.dates.drain(..consumed);
        }
        while self.data.len() / 4 < self.limit {
            let row = match self.reader.read() {
                Ok(Some(row)) => row,
                Ok(None) => break,
                Err(error) => return Err(read_error(&self.path, self.reader.line, error)),
            };
            let fail = |message| invalid(&self.path, row.line, message);
            let prices = self.columns.prices(&row).map_err(fail)?;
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
                self.data.extend_from_slice(&prices);
                if let Some(value) = timestamp {
                    self.dates.push(value);
                }
            }
        }
        let rows = self.data.len() / 4;
        if rows < self.size || (self.drop_last && rows < self.limit) {
            return Ok(0);
        }
        self.count = (rows - self.size) / step + 1;
        let used = self.size + (self.count - 1) * step;
        self.data.truncate(used * 4);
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
    #[pyo3(signature = (path, window_size, batch_size, stride, drop_last, time_column=None))]
    fn new(
        path: PathBuf,
        window_size: usize,
        batch_size: usize,
        stride: usize,
        drop_last: bool,
        time_column: Option<String>,
    ) -> PyResult<Self> {
        if window_size == 0 || batch_size == 0 || stride == 0 {
            return Err(PyValueError::new_err(
                "window_size, batch_size and stride must be positive",
            ));
        }
        let limit = (batch_size - 1)
            .checked_mul(stride.min(window_size))
            .and_then(|n| n.checked_add(window_size))
            .filter(|&n| n <= isize::MAX as usize / size_of::<[f64; 4]>())
            .ok_or_else(|| PyValueError::new_err("CSV window dimensions are too large"))?;
        let mut reader = Records::new(BufReader::with_capacity(64 * 1024, File::open(&path)?))?;
        let columns = match reader.read() {
            Ok(Some(header)) => Columns::new(&header, time_column.as_deref())
                .map_err(|message| invalid(&path, header.line, message))?,
            Ok(None) => return Err(invalid(&path, reader.line, "missing CSV header")),
            Err(error) => return Err(read_error(&path, reader.line, error)),
        };
        Ok(Self {
            path,
            reader,
            columns,
            size: window_size,
            stride,
            limit,
            drop_last,
            position: 0,
            awareness: None,
            data: Vec::new(),
            dates: Vec::new(),
            count: 0,
        })
    }

    fn advance(&mut self, py: Python<'_>) -> PyResult<usize> {
        py.detach(|| self.fill())
    }

    fn ohlc<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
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

    fn render<'py>(
        &self,
        py: Python<'py>,
        height: usize,
        width: usize,
        use_axis: bool,
    ) -> PyResult<Bound<'py, PyArray4<u8>>> {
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

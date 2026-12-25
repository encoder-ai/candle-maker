use super::records::Record;
use std::collections::{HashMap, HashSet};

/// An absent feature or target selection is resolved from the CSV header.
pub(super) type ForecastSpec = (usize, Option<Vec<String>>, Option<Vec<String>>);

const OHLC: [&str; 4] = ["open", "high", "low", "close"];
const TIME_NAMES: [&str; 4] = ["date", "datetime", "timestamp", "time"];

#[derive(Clone)]
pub(super) struct Forecast {
    pub horizon: usize,
    pub features: usize,
    // Indices into one packed row, in the requested output order.
    pub targets: Vec<usize>,
}

#[derive(Clone)]
pub(super) struct Columns {
    count: usize,
    numeric: Vec<usize>,
    pub names: Vec<String>,
    pub time: Option<usize>,
    pub ohlc: Option<[usize; 4]>,
    pub lines: Vec<usize>,
    pub forecast: Option<Forecast>,
}

impl Columns {
    pub fn new(
        header: &Record<'_>,
        time_column: Option<&str>,
        forecast: Option<ForecastSpec>,
        images: bool,
        line_columns: Option<Vec<String>>,
    ) -> Result<Self, String> {
        // Resolve once per iterator. Never infer numeric types by sampling
        // data rows: a malformed first value must not hide an entire series.
        let names: Vec<_> = (0..header.len()).map(|i| header.field(i).trim()).collect();
        let mut lookup = HashMap::new();
        for (i, name) in names.iter().enumerate() {
            lookup
                .entry(name.to_lowercase())
                .and_modify(|v| *v = None)
                .or_insert(Some(i));
        }
        let find = |name: &str| {
            lookup
                .get(&name.trim().to_lowercase())
                .copied()
                .flatten()
                .ok_or_else(|| format!("CSV header must contain exactly one '{name}' column"))
        };
        let time = time_column.map(find).transpose()?;
        let has_ohlc = OHLC.iter().all(|&key| lookup.contains_key(key));
        let images = (images || forecast.is_none()) && line_columns.is_none();
        if images && !has_ohlc {
            return Err("image mode requires open, high, low, close columns. Use output_type='ts' for other series".into());
        }
        let series = || {
            names
                .iter()
                .enumerate()
                .filter(|(i, name)| match time {
                    Some(t) => *i != t,
                    None => !TIME_NAMES.contains(&name.to_lowercase().as_str()),
                })
                .map(|(_, name)| name.to_string())
                .collect::<Vec<_>>()
        };
        let (mut numeric, forecast) = if let Some((horizon, features, targets)) = forecast {
            let features = match features {
                Some(selected) => selected,
                None if has_ohlc => OHLC.map(String::from).to_vec(),
                None => series(),
            };
            let targets = targets.as_deref().unwrap_or(&features);
            if horizon == 0 || features.is_empty() || targets.is_empty() {
                return Err("forecast requires a positive horizon, features and targets".into());
            }
            if features.iter().chain(targets).any(|s| s.trim().is_empty()) {
                return Err("empty numeric column name, specify feature_columns explicitly".into());
            }
            // Store features first so most lookbacks can use one contiguous copy.
            // A target already present as a feature is parsed only once.
            let mut numeric = Vec::new();
            let mut packed = HashMap::new();
            for name in &features {
                let col = find(name)?;
                if packed.insert(col, numeric.len()).is_some() {
                    return Err(format!("duplicate feature '{name}'"));
                }
                numeric.push(col);
            }
            let mut indices = Vec::new();
            let mut seen = HashSet::new();
            for name in targets {
                let col = find(name)?;
                let index = *packed.entry(col).or_insert_with(|| {
                    numeric.push(col);
                    numeric.len() - 1
                });
                if !seen.insert(index) {
                    return Err(format!("duplicate target '{name}'"));
                }
                indices.push(index);
            }
            (
                numeric,
                Some(Forecast {
                    horizon,
                    features: features.len(),
                    targets: indices,
                }),
            )
        } else {
            (Vec::new(), None)
        };
        // Reuse selected numeric values and append only missing candle fields.
        let mut pack = |key: &str| -> Result<usize, String> {
            let col = find(key)?;
            Ok(numeric.iter().position(|&i| i == col).unwrap_or_else(|| {
                numeric.push(col);
                numeric.len() - 1
            }))
        };
        let mut ohlc = None;
        if images {
            let mut indices = [0; 4];
            for (index, key) in indices.iter_mut().zip(OHLC) {
                *index = pack(key)?;
            }
            ohlc = Some(indices);
        }
        let mut lines = Vec::new();
        if let Some(mut selection) = line_columns {
            if selection.is_empty() {
                selection = if lookup.contains_key("close") {
                    vec!["close".to_owned()]
                } else {
                    series()
                };
            }
            if selection.is_empty() {
                return Err("line charts require at least one numeric column".into());
            }
            for name in selection {
                let i = pack(&name)?;
                if lines.contains(&i) {
                    return Err(format!("duplicate line column '{name}'"));
                }
                lines.push(i);
            }
        }
        if time.is_some_and(|t| numeric.contains(&t)) {
            return Err("time_column cannot also be a numeric feature or target".into());
        }
        Ok(Self {
            count: header.len(),
            names: numeric.iter().map(|&i| names[i].to_owned()).collect(),
            numeric,
            time,
            ohlc,
            lines,
            forecast,
        })
    }

    pub fn width(&self) -> usize {
        self.numeric.len()
    }

    pub fn check_width(&self, row: &Record<'_>) -> Result<(), String> {
        if row.len() != self.count {
            return Err(format!(
                "expected {} fields, found {}",
                self.count,
                row.len()
            ));
        }
        Ok(())
    }

    pub fn read(&self, row: &Record<'_>, values: &mut [f64]) -> Result<(), String> {
        self.check_width(row)?;
        for (i, (value, &col)) in values.iter_mut().zip(&self.numeric).enumerate() {
            *value = row.field(col).trim().parse().map_err(|_| {
                format!("invalid number in column {} ('{}')", col + 1, self.names[i])
            })?;
            if !value.is_finite() {
                return Err(format!(
                    "nonfinite value in column {} ('{}')",
                    col + 1,
                    self.names[i]
                ));
            }
        }
        if let Some(indices) = self.ohlc {
            let [open, high, low, close] = indices.map(|i| values[i]);
            if !(low <= open && open <= high && low <= close && close <= high) {
                return Err(
                    "invalid OHLC: expected finite prices and low <= open/close <= high".into(),
                );
            }
        }
        Ok(())
    }
}

impl Forecast {
    /// Split each window at the same row for both outputs. Only the rows
    /// after the lookback may contribute to y, even when columns overlap.
    pub fn write(
        &self,
        rows: &[f64],
        width: usize,
        step: usize,
        lookback: usize,
        x: Option<&mut [f64]>,
        y: Option<&mut [f64]>,
    ) {
        let split = lookback * width;
        let contiguous_targets = self.targets.iter().copied().eq(0..width);
        let samples = rows
            .windows(split + self.horizon * width)
            .step_by(step * width);
        if let Some(x) = x {
            for (window, x) in samples
                .clone()
                .zip(x.chunks_exact_mut(lookback * self.features))
            {
                let past = &window[..split];
                if self.features == width {
                    x.copy_from_slice(past);
                } else {
                    for (src, dst) in past
                        .chunks_exact(width)
                        .zip(x.chunks_exact_mut(self.features))
                    {
                        dst.copy_from_slice(&src[..self.features]);
                    }
                }
            }
        }
        if let Some(y) = y {
            for (window, y) in samples.zip(y.chunks_exact_mut(self.horizon * self.targets.len())) {
                let future = &window[split..];
                if contiguous_targets {
                    y.copy_from_slice(future);
                } else {
                    for (src, dst) in future
                        .chunks_exact(width)
                        .zip(y.chunks_exact_mut(self.targets.len()))
                    {
                        for (value, &index) in dst.iter_mut().zip(&self.targets) {
                            *value = src[index];
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::records::Records;
    use super::*;

    #[test]
    fn generic_forecast_infers_file_order_without_a_clock() {
        let mut records = Records::new(&b"wind,rain,pressure\n"[..]).unwrap();
        let header = records.read().unwrap().unwrap();
        let columns = Columns::new(&header, None, Some((4, None, None)), false, None).unwrap();
        assert_eq!(columns.numeric, [0, 1, 2]);
        assert_eq!(columns.forecast.unwrap().targets, [0, 1, 2]);
        assert!(Columns::new(&header, None, None, true, None).is_err());
    }

    #[test]
    fn non_candle_columns_keep_target_order_and_exclude_time() {
        let mut records = Records::new(&b" HUFL ,date,HULL,OT\n"[..]).unwrap();
        let header = records.read().unwrap().unwrap();
        for time in [None, Some("Date")] {
            let spec = (1, None, Some(vec!["ot".into(), "HUFL".into()]));
            let columns = Columns::new(&header, time, Some(spec), false, None).unwrap();
            assert_eq!(columns.numeric, [0, 2, 3]);
            assert_eq!(columns.names, ["HUFL", "HULL", "OT"]);
            assert_eq!(columns.forecast.unwrap().targets, [2, 0]);
        }
    }

    #[test]
    fn time_cannot_be_a_forecast_target() {
        let mut records = Records::new(&b"sampled,temperature\n"[..]).unwrap();
        let header = records.read().unwrap().unwrap();
        let spec = (1, None, Some(vec!["sampled".into()]));
        assert!(Columns::new(&header, Some("sampled"), Some(spec), false, None).is_err());
    }

    #[test]
    fn shared_targets_are_parsed_once_and_written_in_requested_order() {
        let mut records = Records::new(&b"Temp,rain,pressure\n1,2,3\n"[..]).unwrap();
        let spec = (
            2,
            Some(vec!["rain".into(), "temp".into()]),
            Some(vec!["pressure".into(), "RAIN".into()]),
        );
        let columns = Columns::new(
            &records.read().unwrap().unwrap(),
            None,
            Some(spec),
            false,
            None,
        )
        .unwrap();
        assert_eq!(columns.width(), 3);
        let mut first = [0.; 3];
        columns
            .read(&records.read().unwrap().unwrap(), &mut first)
            .unwrap();
        assert_eq!(first, [2., 1., 3.]);
        let rows = [2., 1., 3., 5., 4., 6., 8., 7., 9., 11., 10., 12.];
        let mut x = [0.; 4];
        let mut y = [0.; 8];
        columns
            .forecast
            .unwrap()
            .write(&rows, 3, 1, 1, Some(&mut x), Some(&mut y));
        assert_eq!(x, [2., 1., 5., 4.]);
        assert_eq!(y, [6., 5., 9., 8., 9., 8., 12., 11.]);
    }

    #[test]
    fn chart_and_numeric_outputs_share_packed_columns() {
        let mut records = Records::new(&b"close,volume,high,open,low\n2,10,3,1,0\n"[..]).unwrap();
        let spec = (
            1,
            Some(vec!["volume".into(), "close".into()]),
            Some(vec!["close".into()]),
        );
        let columns = Columns::new(
            &records.read().unwrap().unwrap(),
            None,
            Some(spec),
            true,
            None,
        )
        .unwrap();
        assert_eq!(columns.width(), 5);
        let mut row = [0.; 5];
        columns
            .read(&records.read().unwrap().unwrap(), &mut row)
            .unwrap();
        assert_eq!(columns.ohlc.unwrap().map(|i| row[i]), [1., 3., 0., 2.]);
        let rows = [row, [20., 4., 2., 4., 1.]].concat();
        let forecast = columns.forecast.unwrap();
        let mut x = [0.; 2];
        let mut y = [0.; 1];
        forecast.write(&rows, 5, 1, 1, Some(&mut x), None);
        forecast.write(&rows, 5, 1, 1, None, Some(&mut y));
        assert_eq!(x, [10., 2.]);
        assert_eq!(y, [4.]);
    }

    #[test]
    fn contiguous_lookbacks_end_before_their_own_targets() {
        let forecast = Forecast {
            horizon: 1,
            features: 1,
            targets: vec![0],
        };
        let mut x = [0.; 4];
        let mut y = [0.; 2];
        forecast.write(&[1., 2., 3., 4., 5.], 1, 2, 2, Some(&mut x), Some(&mut y));
        assert_eq!(x, [1., 2., 3., 4.]);
        assert_eq!(y, [3., 5.]);
    }
}

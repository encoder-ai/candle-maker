use super::records::Record;

/// (horizon, feature names, target names) supplied by DataLoader.
pub(super) type ForecastSpec = (usize, Vec<String>, Vec<String>);

pub(super) struct Forecast {
    pub horizon: usize,
    pub features: usize,
    // Indices into one packed row, in the requested output order.
    pub targets: Vec<usize>,
}

pub(super) struct Columns {
    count: usize,
    numeric: Vec<usize>,
    pub time: Option<usize>,
    pub forecast: Option<Forecast>,
}

impl Columns {
    pub fn new(
        header: &Record<'_>,
        time_column: Option<&str>,
        forecast: Option<ForecastSpec>,
    ) -> Result<Self, String> {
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
        let time = time_column.map(find).transpose()?;
        let (numeric, forecast) = if let Some((horizon, features, targets)) = forecast {
            if horizon == 0 || features.is_empty() || targets.is_empty() {
                return Err("forecast requires a positive horizon, features and targets".into());
            }
            // Store features first so most lookbacks can use one contiguous copy.
            // A target already present as a feature is parsed only once.
            let mut numeric = Vec::new();
            for name in &features {
                let col = find(name)?;
                if numeric.contains(&col) {
                    return Err(format!("duplicate feature '{name}'"));
                }
                numeric.push(col);
            }
            let mut indices = Vec::new();
            for name in targets {
                let col = find(&name)?;
                let index = numeric.iter().position(|&i| i == col).unwrap_or_else(|| {
                    numeric.push(col);
                    numeric.len() - 1
                });
                if indices.contains(&index) {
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
            (
                vec![find("open")?, find("high")?, find("low")?, find("close")?],
                None,
            )
        };
        Ok(Self {
            count: header.len(),
            numeric,
            time,
            forecast,
        })
    }

    pub fn width(&self) -> usize {
        self.numeric.len()
    }

    pub fn read(&self, row: &Record<'_>, values: &mut [f64]) -> Result<(), String> {
        if row.len() != self.count {
            return Err(format!(
                "expected {} fields, found {}",
                self.count,
                row.len()
            ));
        }
        for (value, &col) in values.iter_mut().zip(&self.numeric) {
            *value = row
                .field(col)
                .trim()
                .parse()
                .map_err(|_| format!("invalid number in column {}", col + 1))?;
            if !value.is_finite() {
                return Err(format!("nonfinite value in column {}", col + 1));
            }
        }
        if self.forecast.is_none() {
            let [open, high, low, close] = [values[0], values[1], values[2], values[3]];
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
        x: &mut [f64],
        y: &mut [f64],
    ) {
        let split = lookback * width;
        let contiguous_targets = self.targets.iter().copied().eq(0..width);
        let samples = rows
            .windows(split + self.horizon * width)
            .step_by(step * width);
        let xs = x.chunks_exact_mut(lookback * self.features);
        let ys = y.chunks_exact_mut(self.horizon * self.targets.len());
        for ((window, x), y) in samples.zip(xs).zip(ys) {
            let (past, future) = window.split_at(split);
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

#[cfg(test)]
mod tests {
    use super::super::records::Records;
    use super::*;

    #[test]
    fn shared_targets_are_parsed_once_and_written_in_requested_order() {
        let mut records = Records::new(&b"Temp,rain,pressure\n1,2,3\n"[..]).unwrap();
        let spec = (
            2,
            vec!["rain".into(), "temp".into()],
            vec!["pressure".into(), "RAIN".into()],
        );
        let columns = Columns::new(&records.read().unwrap().unwrap(), None, Some(spec)).unwrap();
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
            .write(&rows, 3, 1, 1, &mut x, &mut y);
        assert_eq!(x, [2., 1., 5., 4.]);
        assert_eq!(y, [6., 5., 9., 8., 9., 8., 12., 11.]);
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
        forecast.write(&[1., 2., 3., 4., 5.], 1, 2, 2, &mut x, &mut y);
        assert_eq!(x, [1., 2., 3., 4.]);
        assert_eq!(y, [3., 5.]);
    }
}

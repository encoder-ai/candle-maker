//! Window-local line and close-based price movement charts.
use super::{axis, CandleX, Plot, TimeTicks};
use pyo3::{exceptions::PyValueError, PyResult};

type Names = (String, String);
type Color = [u8; 3];
type ColorSpec = (
    Option<Color>,
    Option<Color>,
    Option<Color>,
    Vec<Color>,
    Option<Color>,
);
pub type ChartSpec = (String, Option<f64>, usize, Option<Names>, Option<ColorSpec>);

#[derive(Clone)]
pub(super) struct Colors {
    pub background: Color,
    pub up: Color,
    pub down: Color,
    pub axis: Color,
    lines: Vec<Color>,
}

impl Colors {
    const DEFAULT: Self = Self {
        background: [0; 3],
        up: [0, 255, 0],
        down: [255, 0, 0],
        axis: [200; 3],
        lines: Vec::new(),
    };

    fn new(options: Option<ColorSpec>) -> Self {
        let Some((background, up, down, lines, axis)) = options else {
            return Self::DEFAULT;
        };
        Self {
            background: background.unwrap_or(Self::DEFAULT.background),
            up: up.unwrap_or(Self::DEFAULT.up),
            down: down.unwrap_or(Self::DEFAULT.down),
            axis: axis.unwrap_or(Self::DEFAULT.axis),
            lines,
        }
    }

    fn line(&self, channel: usize) -> Color {
        let palette = if self.lines.is_empty() {
            &PALETTE[..]
        } else {
            &self.lines
        };
        palette[channel % palette.len()]
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Candle,
    Ohlc,
    Hollow,
    Line(usize),
    Renko,
    Pnf,
}

#[derive(Clone)]
pub struct Style {
    pub(super) colors: Colors,
    pub(super) kind: Kind,
    pub(super) size: Option<f64>,
    reversal: usize,
    names: Option<Names>,
}

impl Style {
    pub(super) const CANDLE: Self = Self {
        colors: Colors::DEFAULT,
        kind: Kind::Candle,
        size: None,
        reversal: 3,
        names: None,
    };

    pub fn new(spec: Option<ChartSpec>, channels: usize) -> PyResult<Self> {
        let Some((name, size, reversal, names, colors)) = spec else {
            return Ok(Self::CANDLE);
        };
        let kind = match name.as_str() {
            "candle" => Kind::Candle,
            "ohlc" => Kind::Ohlc,
            "hollow" => Kind::Hollow,
            "line" if channels > 0 => Kind::Line(channels),
            "renko" => Kind::Renko,
            "pnf" => Kind::Pnf,
            _ => return Err(PyValueError::new_err("invalid plot type or channel count")),
        };
        if size
            .is_some_and(|s| !s.is_finite() || s <= 0.0 || !matches!(kind, Kind::Renko | Kind::Pnf))
            || reversal == 0
        {
            return Err(PyValueError::new_err("invalid movement chart settings"));
        }
        if let Some((x, y)) = &names {
            if [x, y]
                .iter()
                .any(|label| label.is_empty() || label.len() > 9 || !label.is_ascii())
            {
                return Err(PyValueError::new_err("invalid axis names"));
            }
        }
        Ok(Self {
            colors: Colors::new(colors),
            kind,
            size,
            reversal,
            names,
        })
    }

    pub fn time_based(&self) -> bool {
        !matches!(self.kind, Kind::Pnf | Kind::Renko)
    }

    pub fn channels(&self) -> usize {
        if let Kind::Line(n) = self.kind {
            n
        } else {
            4
        }
    }

    pub(super) fn axis_names(&self, dated: bool) -> (&str, &str) {
        if let Some((x, y)) = &self.names {
            return (x, y);
        }
        let x = match self.kind {
            Kind::Renko => "BRICK",
            Kind::Pnf => "COLUMN",
            _ if dated => "TIME",
            _ => "INDEX",
        };
        (
            x,
            if matches!(self.kind, Kind::Line(_)) {
                "VALUE"
            } else {
                "PRICE"
            },
        )
    }
}

const PALETTE: [Color; 8] = [
    [72, 185, 255],
    [255, 183, 64],
    [68, 229, 169],
    [238, 115, 176],
    [183, 142, 255],
    [240, 232, 99],
    [255, 109, 91],
    [184, 210, 229],
];

struct Canvas<'a> {
    pixels: &'a mut [u8],
    width: usize,
    plot: Plot,
}

impl Canvas<'_> {
    fn dot(&mut self, x: usize, y: usize, color: Color) {
        let offset = ((self.plot.y + y) * self.width + self.plot.x + x) * 3;
        self.pixels[offset..offset + 3].copy_from_slice(&color);
    }

    fn segment(&mut self, from: (usize, usize), to: (usize, usize), color: Color) {
        let (mut x, mut y) = (from.0 as isize, from.1 as isize);
        let (tx, ty) = (to.0 as isize, to.1 as isize);
        let dx = (tx - x).abs();
        let dy = -(ty - y).abs();
        let sx = if x < tx { 1 } else { -1 };
        let sy = if y < ty { 1 } else { -1 };
        let mut err = dx + dy;
        loop {
            self.dot(x as usize, y as usize, color);
            if x == tx && y == ty {
                break;
            }
            let twice = 2 * err;
            if twice >= dy {
                err += dy;
                x += sx;
            }
            if twice <= dx {
                err += dx;
                y += sy;
            }
        }
    }

    fn marker(&mut self, x: usize, y: usize, r: usize, rising: bool, color: Color) {
        let r = r
            .min(x)
            .min(y)
            .min(self.plot.width - 1 - x)
            .min(self.plot.height - 1 - y);
        if rising {
            self.segment((x - r, y - r), (x + r, y + r), color);
            self.segment((x - r, y + r), (x + r, y - r), color);
        } else {
            // Trace the eight symmetries of a circle with integer coordinates.
            let (mut a, mut b) = (r as isize, 0isize);
            let mut err = 1 - a;
            while a >= b {
                for (u, v) in [
                    (a, b),
                    (b, a),
                    (-a, b),
                    (-b, a),
                    (a, -b),
                    (b, -a),
                    (-a, -b),
                    (-b, -a),
                ] {
                    self.dot(x.wrapping_add_signed(u), y.wrapping_add_signed(v), color);
                }
                b += 1;
                if err < 0 {
                    err += 2 * b + 1
                } else {
                    a -= 1;
                    err += 2 * (b - a) + 1
                }
            }
        }
    }
}

fn y_position(plot: Plot, fraction: f64) -> usize {
    let pad = plot.padding();
    pad + ((plot.height - 1 - 2 * pad) as f64 * fraction.clamp(0., 1.)).round() as usize
}

pub(super) fn lines(
    image: &mut [u8],
    sample: &[f64],
    plot: Plot,
    width: usize,
    channels: usize,
    ticks: Option<&TimeTicks>,
    colors: &Colors,
) {
    let mut canvas = Canvas {
        pixels: image,
        width,
        plot,
    };
    let count = sample.len() / channels;
    let low = sample.iter().copied().fold(f64::INFINITY, f64::min);
    let high = sample.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let scale = low.abs().max(high.abs()).max(f64::MIN_POSITIVE);
    let span = high / scale - low / scale;
    for channel in 0..channels {
        let mut prev = None;
        let color = colors.line(channel);
        for (i, row) in sample.chunks_exact(channels).enumerate() {
            let x = CandleX::new(i, count, plot.width).center;
            let y = if span == 0. {
                (plot.height - 1) / 2
            } else {
                y_position(plot, (high / scale - row[channel] / scale) / span)
            };
            if let Some(last) = prev {
                canvas.segment(last, (x, y), color)
            } else {
                canvas.dot(x, y, color)
            }
            prev = Some((x, y));
        }
    }
    if plot.x != 0 {
        axis::draw(image, width, plot, low, high, count, ticks)
    }
}

// Each run begins just before its first mark and ends on the last completed level.
// Consecutive closes in the same direction extend the last run.
#[derive(Debug, PartialEq)]
struct Run {
    start: i32,
    end: i32,
}

fn runs(levels: impl Iterator<Item = f64>, renko: bool, reversal: usize) -> Vec<Run> {
    let mut runs: Vec<Run> = Vec::new();
    let mut last = 0;
    for level in levels {
        let delta = level - last as f64;
        let direction = if delta > 0. { 1 } else { -1 };
        // Snap only floating-point roundoff at an exact box boundary.
        let steps = (delta.abs() + 1e-10).floor() as i32;
        if steps == 0 {
            continue;
        }
        let end = last + direction * steps;
        if let Some(run) = runs.last_mut() {
            if (run.end - run.start).signum() == direction {
                run.end = end;
                last = end;
                continue;
            }
            if (steps as usize) < if renko { 2 } else { reversal } {
                continue;
            }
        }
        let start = if renko && !runs.is_empty() {
            last + direction
        } else {
            last
        };
        runs.push(Run { start, end });
        last = end;
    }
    runs
}

pub(super) fn movement(image: &mut [u8], sample: &[f64], plot: Plot, width: usize, style: &Style) {
    let mut canvas = Canvas {
        pixels: image,
        width,
        plot,
    };
    let closes = sample.chunks_exact(4).map(|row| row[3]);
    let first = sample[3];
    let renko = style.kind == Kind::Renko;
    // Scale automatic sizes before subtraction for extreme finite inputs.
    let (scale, step) = if let Some(size) = style.size {
        (1., size)
    } else {
        let (lo, hi) = closes
            .clone()
            .fold((first, first), |(lo, hi), v| (lo.min(v), hi.max(v)));
        let scale = lo.abs().max(hi.abs()).max(f64::MIN_POSITIVE);
        (scale, (hi / scale - lo / scale) / 16.)
    };
    let base = first / scale;
    let levels = closes.map(|v| {
        if step == 0. {
            0.
        } else {
            (v / scale - base) / step
        }
    });
    let runs = runs(levels, renko, style.reversal);
    if runs.is_empty() {
        let x = (plot.width - 1) / 2;
        let y = (plot.height - 1) / 2;
        canvas.segment(
            (x.saturating_sub(2), y),
            ((x + 2).min(plot.width - 1), y),
            style.colors.line(0),
        );
        if plot.x != 0 {
            axis::draw(image, width, plot, first, first, 1, None)
        }
        return;
    }
    let lo = runs.iter().map(|r| r.start.min(r.end)).min().unwrap();
    let hi = runs.iter().map(|r| r.start.max(r.end)).max().unwrap();
    let pad = if renko { 0. } else { 0.5 };
    let span = (hi - lo) as f64 + 2. * pad;
    let y = |k: i32| y_position(plot, ((hi - k) as f64 + pad) / span);
    let count = if renko {
        runs.iter().map(|r| r.end.abs_diff(r.start) as usize).sum()
    } else {
        runs.len()
    };
    let radius = ((plot.width / count)
        .min(((plot.height - 1 - 2 * plot.padding()) as f64 / span) as usize)
        .saturating_sub(1)
        / 2)
    .min(12);
    let mut column = 0;
    for run in runs {
        let sign = (run.end - run.start).signum();
        let color = if sign > 0 {
            style.colors.up
        } else {
            style.colors.down
        };
        let mut k = run.start;
        while k != run.end {
            let pos = CandleX::new(column, count, plot.width);
            let next = k + sign;
            if renko {
                let (a, b) = (y(k), y(next));
                for row in a.min(b)..=a.max(b) {
                    let start = ((plot.y + row) * width + plot.x + pos.left) * 3;
                    let len = (pos.right - pos.left + 1) * 3;
                    for p in canvas.pixels[start..start + len].chunks_exact_mut(3) {
                        p.copy_from_slice(&color);
                    }
                }
                column += 1;
            } else {
                canvas.marker(pos.center, y(next), radius, sign > 0, color);
            }
            k = next;
        }
        if !renko {
            column += 1;
        }
    }
    if plot.x != 0 {
        let price = |level: f64| ((base + level * step) * scale).clamp(f64::MIN, f64::MAX);
        axis::draw(
            image,
            width,
            plot,
            price(lo as f64 - pad),
            price(hi as f64 + pad),
            count,
            None,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn renko_skips_one_level_when_reversing() {
        assert_eq!(
            runs([0., 2.8, 1., 3., 1., 0.].into_iter(), true, 3),
            [Run { start: 0, end: 3 }, Run { start: 2, end: 0 }]
        );
    }
    #[test]
    fn point_and_figure_uses_complete_reversals() {
        assert_eq!(
            runs([0., 3.9, 1., 4., 1.1, 1., 2.].into_iter(), false, 3),
            [Run { start: 0, end: 4 }, Run { start: 4, end: 1 }]
        );
    }
}

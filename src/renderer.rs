use crate::axis::{self, Plot, TimeTicks};
use rayon::prelude::*;
use std::alloc::{alloc_zeroed, Layout};
use std::cell::RefCell;

mod charts;
use charts::Kind;
pub use charts::{ChartSpec, Style};

static DEFAULT_STYLE: Style = Style::CANDLE;

#[derive(Clone, Copy)]
struct CandleX {
    center: usize,
    left: usize,
    right: usize,
}

impl CandleX {
    fn new(i: usize, candles: usize, width: usize) -> Self {
        let spacing = width as f64 / candles as f64;
        let center = (((i as f64 + 0.5) * spacing).floor() as usize).min(width - 1);
        let left = (((i as f64 + 0.15) * spacing).floor() as usize).min(width - 1);
        let right = ((((i as f64 + 0.85) * spacing).ceil() as usize).saturating_sub(1))
            .max(left)
            .min(width - 1);
        Self {
            center,
            left,
            right,
        }
    }
}

struct CandlePositions {
    candles: usize,
    width: usize,
    coordinates: Vec<CandleX>,
}

thread_local! {
    // Bounded cache per calling thread. Only layout is cached, never pixels or
    // caller data. Rayon borrows this immutable slice until its workers join.
    static POSITIONS: RefCell<Option<CandlePositions>> = const { RefCell::new(None) };
}

#[derive(Debug)]
pub enum RenderError {
    Invalid(String),
    Allocation(String),
}

#[derive(Clone, Copy, Default)]
pub struct RenderOptions<'a> {
    pub style: Option<&'a Style>,
    /// Two image buffers are live when a forecast renders both sides.
    pub paired_images: bool,
    pub use_axis: bool,
    pub time_labels: Option<&'a [Option<TimeTicks>]>,
    /// CSV batches can share rows. Dense NumPy batches use the full sample length.
    pub window_stride: Option<usize>,
}

struct RenderLayout<'a> {
    style: &'a Style,
    plot: Plot,
    width: usize,
    stride: usize,
    time_labels: Option<&'a [Option<TimeTicks>]>,
}

pub fn render(
    data: &[f64],
    batch: usize,
    candles: usize,
    height: usize,
    width: usize,
    options: RenderOptions<'_>,
) -> Result<Vec<u8>, RenderError> {
    let stride = options.window_stride.unwrap_or(candles);
    let style = options.style.unwrap_or(&DEFAULT_STYLE);
    let (sample_len, image_len, total_len) =
        validate(data, batch, candles, stride, height, width, style)?;
    let plot = Plot::new(height, width, options.use_axis, style.colors.axis)
        .map_err(|message| RenderError::Invalid(message.into()))?;
    axis::validate_time_labels(options.time_labels, batch, candles, options.use_axis)
        .map_err(|message| RenderError::Invalid(message.into()))?;
    let mut output = zeroed_buffer(total_len)?;
    draw_batch(
        &mut output,
        data,
        sample_len,
        image_len,
        RenderLayout {
            style,
            plot,
            width,
            stride,
            time_labels: options.time_labels,
        },
        Background::fresh(style.colors.background),
    );
    Ok(output)
}

pub fn render_into(
    data: &[f64],
    batch: usize,
    candles: usize,
    height: usize,
    width: usize,
    output: &mut [u8],
    options: RenderOptions<'_>,
) -> Result<(), RenderError> {
    // Validate everything before modifying caller-owned output.
    let stride = options.window_stride.unwrap_or(candles);
    let style = options.style.unwrap_or(&DEFAULT_STYLE);
    let (sample_len, image_len, total_len) =
        validate(data, batch, candles, stride, height, width, style)?;
    let plot = Plot::new(height, width, options.use_axis, style.colors.axis)
        .map_err(|message| RenderError::Invalid(message.into()))?;
    axis::validate_time_labels(options.time_labels, batch, candles, options.use_axis)
        .map_err(|message| RenderError::Invalid(message.into()))?;
    if output.len() != total_len {
        return Err(RenderError::Invalid(
            "output size does not match image batch".into(),
        ));
    }
    draw_batch(
        output,
        data,
        sample_len,
        image_len,
        RenderLayout {
            style,
            plot,
            width,
            stride,
            time_labels: options.time_labels,
        },
        Background::reused(
            style.colors.background,
            image_len,
            total_len,
            options.paired_images,
        ),
    );
    Ok(())
}

fn validate(
    data: &[f64],
    batch: usize,
    candles: usize,
    stride: usize,
    height: usize,
    width: usize,
    style: &Style,
) -> Result<(usize, usize, usize), RenderError> {
    if candles == 0 || height == 0 || width == 0 {
        return Err(RenderError::Invalid(
            "candles, height and width must be positive".into(),
        ));
    }
    let channels = style.channels();
    let sample_len = candles
        .checked_mul(channels)
        .ok_or_else(|| RenderError::Invalid("input shape is too large".into()))?;
    let expected = if batch == 0 {
        Some(0)
    } else {
        (batch - 1)
            .checked_mul(stride)
            .and_then(|offset| offset.checked_add(candles))
            .and_then(|rows| rows.checked_mul(channels))
    };
    // A projected forecast window may be shorter than the step between samples.
    if stride == 0 || expected != Some(data.len()) {
        return Err(RenderError::Invalid(
            "input shape does not match data".into(),
        ));
    }
    if matches!(style.kind, Kind::Line(_)) {
        if !data.iter().all(|v| v.is_finite()) {
            return Err(RenderError::Invalid("line values must be finite".into()));
        }
    } else {
        for (i, candle) in data.chunks_exact(4).enumerate() {
            let [open, high, low, close] = [candle[0], candle[1], candle[2], candle[3]];
            if !candle.iter().all(|value| value.is_finite())
                || low > high
                || low > open.min(close)
                || high < open.max(close)
            {
                return Err(RenderError::Invalid(format!(
                    "invalid OHLC at sample {}, candle {}: values must be finite and low <= open/close <= high",
                    i / candles, i % candles
                )));
            }
        }
    }
    if let Some(size) = style.size {
        // Check before touching caller-owned output. Do not expand an unbounded
        // number of price levels for a tiny user-specified brick or box.
        for sample in data.windows(sample_len).step_by(stride * channels) {
            let first = sample[3];
            if sample
                .chunks_exact(4)
                .any(|c| ((c[3] - first) / size).abs() > 4096.0)
            {
                return Err(RenderError::Invalid("brick_size or box_size too small for price range (4096 levels from first close)".into()));
            }
        }
    }
    // Check even empty-batch dimensions, since NumPy strides must fit isize.
    let image_len = height
        .checked_mul(width)
        .and_then(|size| size.checked_mul(3))
        .filter(|&size| size <= isize::MAX as usize)
        .ok_or_else(|| RenderError::Invalid("image dimensions are too large".into()))?;
    let total_len = batch
        .checked_mul(image_len)
        .filter(|&size| size <= isize::MAX as usize)
        .ok_or_else(|| RenderError::Invalid("image batch is too large".into()))?;
    Ok((sample_len, image_len, total_len))
}

fn zeroed_buffer(len: usize) -> Result<Vec<u8>, RenderError> {
    if len == 0 {
        return Ok(Vec::new());
    }
    if len <= 512 * 1024 {
        // For small buffers, reserve + memset benefits from allocator reuse and
        // avoids the overhead of requesting zeroed memory from the system heap.
        let mut output = Vec::new();
        output
            .try_reserve_exact(len)
            .map_err(|error| RenderError::Allocation(error.to_string()))?;
        output.resize(len, 0);
        return Ok(output);
    }
    let layout =
        Layout::array::<u8>(len).map_err(|error| RenderError::Invalid(error.to_string()))?;
    // SAFETY: len is nonzero and Layout checked the allocation size. alloc_zeroed
    // uses the global allocator, initializes all len bytes, and aligns for u8.
    // Vec takes ownership with exactly the same element layout and capacity, so
    // its eventual deallocation matches this allocation. A null pointer is never
    // passed to Vec. No references to uninitialized pixels are created.
    unsafe {
        let pointer = alloc_zeroed(layout);
        if pointer.is_null() {
            return Err(RenderError::Allocation(format!(
                "could not allocate {len} output bytes"
            )));
        }
        Ok(Vec::from_raw_parts(pointer, len, len))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Background {
    Zeroed,
    Byte(u8),
    Pattern([u8; 3]),
}

impl Background {
    fn fresh(color: [u8; 3]) -> Self {
        if color == [0; 3] {
            Self::Zeroed
        } else {
            Self::solid(color)
        }
    }

    fn solid(color: [u8; 3]) -> Self {
        if color == [color[0]; 3] {
            Self::Byte(color[0])
        } else {
            Self::Pattern(color)
        }
    }

    fn reused(color: [u8; 3], image_len: usize, total_len: usize, paired: bool) -> Self {
        // Measured crossover on the CSV workload. Copying a growing RGB
        // prefix helps at 128x128 but costs extra reads on large buffers.
        let budget = if paired { 8 } else { 16 } * 1024 * 1024;
        if (49..=64 * 1024).contains(&image_len) && total_len <= budget {
            Self::Pattern(color)
        } else {
            Self::solid(color)
        }
    }

    fn fill(self, bytes: &mut [u8]) {
        match self {
            Self::Zeroed => (),
            Self::Byte(value) => bytes.fill(value),
            Self::Pattern(color) => fill_pixels(bytes, color),
        }
    }
}

fn fill_pixels(bytes: &mut [u8], color: [u8; 3]) {
    debug_assert_eq!(bytes.len() % 3, 0);
    // Seed 16 RGB pixels and double the initialized region.
    let mut filled = bytes.len().min(48);
    for pixel in bytes[..filled].chunks_exact_mut(3) {
        pixel.copy_from_slice(&color);
    }
    while filled < bytes.len() {
        let count = filled.min(bytes.len() - filled);
        bytes.copy_within(..count, filled);
        filled += count;
    }
}

fn draw_batch(
    output: &mut [u8],
    data: &[f64],
    sample_len: usize,
    image_len: usize,
    layout: RenderLayout<'_>,
    background: Background,
) {
    let RenderLayout {
        style,
        plot,
        width,
        stride,
        time_labels,
    } = layout;
    let candles = sample_len / style.channels();
    let mut process = |positions: Option<&[CandleX]>| {
        let draw = |(index, image): (usize, &mut [u8])| {
            let start = index * stride * style.channels();
            let sample = &data[start..start + sample_len];
            background.fill(image);
            let ticks = time_labels.and_then(|labels| labels[index].as_ref());
            let sample_plot = if ticks.is_some() {
                plot.with_time_labels()
            } else {
                plot
            };
            match style.kind {
                Kind::Line(n) => {
                    charts::lines(image, sample, sample_plot, width, n, ticks, &style.colors)
                }
                Kind::Renko | Kind::Pnf => {
                    charts::movement(image, sample, sample_plot, width, style)
                }
                _ => draw_chart(image, sample, sample_plot, width, positions, ticks, style),
            }
            if plot.x != 0 {
                let (x, y) = style.axis_names(ticks.is_some());
                axis::names(image, width, sample_plot, x, y);
            }
        };
        let batch = output.len() / image_len;
        if batch == 1 || (batch <= 8 && image_len <= 64 * 1024) {
            output.chunks_mut(image_len).enumerate().for_each(draw);
        } else {
            output
                .par_chunks_mut(image_len)
                .enumerate()
                .with_min_len(4)
                .for_each(draw);
        }
    };
    if candles <= 4096 && matches!(style.kind, Kind::Candle | Kind::Ohlc | Kind::Hollow) {
        POSITIONS.with(|cache| {
            let mut cache = cache.borrow_mut();
            if cache
                .as_ref()
                .is_none_or(|entry| entry.candles != candles || entry.width != plot.width)
            {
                *cache = Some(CandlePositions {
                    candles,
                    width: plot.width,
                    coordinates: (0..candles)
                        .map(|i| CandleX::new(i, candles, plot.width))
                        .collect(),
                });
            }
            process(Some(&cache.as_ref().unwrap().coordinates));
        });
    } else {
        process(None);
    }
}

fn draw_chart(
    image: &mut [u8],
    sample: &[f64],
    plot: Plot,
    width: usize,
    positions: Option<&[CandleX]>,
    time_ticks: Option<&TimeTicks>,
    style: &Style,
) {
    let kind = style.kind;
    let low = sample
        .chunks_exact(4)
        .map(|c| c[2])
        .fold(f64::INFINITY, f64::min);
    let high = sample
        .chunks_exact(4)
        .map(|c| c[1])
        .fold(f64::NEG_INFINITY, f64::max);
    // Normalize before subtracting to avoid overflowing on extreme finite data.
    let scale = low.abs().max(high.abs()).max(f64::MIN_POSITIVE);
    let bottom = low / scale;
    let top = high / scale;
    let padding = plot.padding();
    let span = (plot.height - 1 - padding * 2) as f64;
    let to_y = |value: f64| -> usize {
        if low == high {
            plot.y + (plot.height - 1) / 2
        } else {
            let fraction = ((top - value / scale) / (top - bottom)).clamp(0.0, 1.0);
            plot.y + (padding as f64 + fraction * span).round() as usize
        }
    };
    for (i, candle) in sample.chunks_exact(4).enumerate() {
        let [open, high, low, close] = [candle[0], candle[1], candle[2], candle[3]];
        let reference = if kind == Kind::Hollow && i > 0 {
            sample[i * 4 - 1]
        } else {
            open
        };
        let color = if close >= reference {
            style.colors.up
        } else {
            style.colors.down
        };
        let CandleX {
            center,
            left,
            right,
        } = positions.map_or_else(|| CandleX::new(i, sample.len() / 4, plot.width), |xs| xs[i]);
        for y in to_y(high)..=to_y(low) {
            let offset = (y * width + plot.x + center) * 3;
            image[offset..offset + 3].copy_from_slice(&color);
        }
        let open_y = to_y(open);
        let close_y = to_y(close);
        if kind == Kind::Ohlc {
            for (y, first, last) in [(open_y, left, center), (close_y, center, right)] {
                for x in first..=last {
                    let offset = (y * width + plot.x + x) * 3;
                    image[offset..offset + 3].copy_from_slice(&color);
                }
            }
            continue;
        }
        let hollow = kind == Kind::Hollow && close > open;
        for y in open_y.min(close_y)..=open_y.max(close_y) {
            let start = (y * width + plot.x + left) * 3;
            let end = (y * width + plot.x + right + 1) * 3;
            if hollow && y != open_y && y != close_y && right > left + 1 {
                Background::solid(style.colors.background).fill(&mut image[start..end]);
                image[start..start + 3].copy_from_slice(&color);
                image[end - 3..end].copy_from_slice(&color);
                continue;
            }
            for pixel in image[start..end].chunks_exact_mut(3) {
                pixel.copy_from_slice(&color);
            }
        }
    }
    if plot.x != 0 {
        axis::draw(image, width, plot, low, high, sample.len() / 4, time_ticks);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn black_fill_depends_on_live_image_bytes() {
        let black = [0; 3];
        let len = 128 * 128 * 3;
        assert_eq!(Background::fresh(black), Background::Zeroed);
        assert_eq!(
            Background::reused(black, len, 256 * len, false),
            Background::Pattern(black)
        );
        assert_eq!(
            Background::reused(black, len, 256 * len, true),
            Background::Byte(0)
        );
        assert_eq!(
            Background::reused(black, len, 512 * len, false),
            Background::Byte(0)
        );
        assert_eq!(
            Background::reused(black, 4 * len, 4 * len, false),
            Background::Byte(0)
        );
    }

    #[test]
    fn background_fill_preserves_rgb_order_across_copy_boundaries() {
        for n in [0, 1, 15, 16, 17, 31, 32, 33, 257, 16384, 131072] {
            for color in [[255; 3], [0; 3], [30; 3], [9, 41, 136]] {
                let mut bytes = vec![123; n * 3];
                fill_pixels(&mut bytes, color);
                assert_eq!(bytes, color.repeat(n));
            }
        }
    }

    #[test]
    fn overlapping_samples_match_dense_batches() {
        let rows = [1., 3., 0., 2., 2., 3., 1., 1., 1., 5., 0., 4.];
        let dense = [&rows[..8], &rows[4..]].concat();
        let reference = render(&dense, 2, 2, 32, 32, RenderOptions::default()).unwrap();
        let opts = RenderOptions {
            window_stride: Some(1),
            ..Default::default()
        };
        assert_eq!(render(&rows, 2, 2, 32, 32, opts).unwrap(), reference);
        assert!(render(&rows[..8], 2, 2, 32, 32, opts).is_err());
        assert!(render(&rows, usize::MAX, 2, 32, 32, opts).is_err());
    }

    #[test]
    fn candles_between_short_horizons_do_not_change_their_scale() {
        let rows = [1., 3., 0., 2., 1., 10000., -10000., 1., 3., 4., 2., 2.];
        let dense = [&rows[..4], &rows[8..]].concat();
        let reference = render(&dense, 2, 1, 32, 32, RenderOptions::default()).unwrap();
        let opts = RenderOptions {
            window_stride: Some(2),
            ..Default::default()
        };
        assert_eq!(render(&rows, 2, 1, 32, 32, opts).unwrap(), reference);
    }

    #[test]
    fn overflow_is_rejected_before_allocating() {
        assert!(matches!(
            render(&[1.0; 4], 1, 1, usize::MAX, 2, RenderOptions::default()),
            Err(RenderError::Invalid(_))
        ));
    }

    #[test]
    fn shape_mismatch_is_rejected() {
        assert!(matches!(
            render(&[1.0; 4], 2, 1, 8, 8, RenderOptions::default()),
            Err(RenderError::Invalid(_))
        ));
    }

    #[test]
    fn invalid_input_does_not_modify_reused_output() {
        let mut output = vec![123; 8 * 8 * 3];
        assert!(render_into(
            &[2.0, 1.0, 0.0, 2.0],
            1,
            1,
            8,
            8,
            &mut output,
            RenderOptions::default()
        )
        .is_err());
        assert!(output.iter().all(|&pixel| pixel == 123));
    }

    #[test]
    fn output_size_mismatch_is_rejected() {
        assert!(render_into(&[1.0; 4], 1, 1, 8, 8, &mut [0; 8], RenderOptions::default()).is_err());
    }
}

# Candle Maker

`DataLoader` streams a CSV into NumPy batches for forecasting or
chart rendering. Rust reads the file, validates the selected columns,
and builds overlapping windows one batch at a time. For forecasting, choose
numeric arrays, images, or both on each side of an `(X, y)` pair.

| `output_type` | Input | Output per batch |
| --- | --- | --- |
| [`"ts"`](#stream-forecast-pairs) | Numeric time series | `(X, y)` with shapes `(B, lookback, features)` and `(B, horizon, targets)`, both `float64` |
| [`"image"`](#stream-images-from-a-csv) (default), no horizon | OHLC or numeric lines | `(B, height, width, 3)` RGB images, `uint8` |
| [`"image"` with a horizon](#forecast-with-images) | OHLC or numeric lines | Images replace the input, the target, or both |
| [`"both"`](#forecast-with-images) | OHLC or numeric lines | Images accompany the numeric input, target, or both |

For data already in memory, [`render()` and `render_into()`](#render-in-memory-data)
accept numeric arrays or candle dictionaries. No GPU or plotting framework is needed.

See [forecasting from ETTm1](#forecasting-from-ettm1) for a multivariate
CSV without candle columns. Use `output_type="ts"` for numeric pairs or
[`plot_type="line"`](#plot-types-and-axes) to include images.
All modes support [train, validation, and test splits](#train-validation-and-test-splits)
with disjoint source rows. For repeated epochs on a dataset that fits in
RAM, [cache the parsed rows](#cache-parsed-rows) with `cache=True`.

## Install

Requires **Python 3.10+**, **Rust 1.83+**, and a native compiler/linker.
On Windows, install Visual Studio C++ Build Tools with a Windows SDK.
Windows x64 / CPython 3.12 has been tested; Linux and macOS are not yet verified.

```sh
git clone https://github.com/encoder-ai/candle-maker.git
cd candle-maker
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` on Windows
PowerShell, or `source .venv/bin/activate` on Linux/macOS. Then:

```sh
python -m pip install .
```

This compiles the Rust extension in release mode and installs NumPy automatically.
From another Python project, use `python -m pip install /path/to/candle-maker`.
The distribution name is `candle-maker`; the Python import is `candle_maker`.

To distribute without requiring Rust on the receiving machine, install the
development extras and run `maturin build --release --locked`. Install the
resulting wheel from `target/wheels/` on a matching Python version, OS, and CPU
architecture with `python -m pip install path/to/package.whl`.

## Plot types and axes

`DataLoader`, `render()` and `render_into()` share the same `plot_type`
argument and [color options](#chart-colors). These six charts show the same 48 hourly BTCUSDT rows from
May 30–31, 2025. All pixels inside the charts, including the labels,
come from the Rust renderer.

![Six charts of the same BTCUSDT window with labeled axes](docs/assets/plot-types.png)

| `plot_type` | What each image shows | Horizontal axis |
| --- | --- | --- |
| `"candle"` (default) | Filled open-to-close bodies with high and low wicks | Row or time |
| `"line"` | One or more numeric series on a shared vertical scale | Row or time |
| `"ohlc"` | Low-to-high bar with open on the left and close on the right | Row or time |
| `"hollow"` | Hollow bodies for close above open, filled otherwise. Color compares close to the previous close in this window. The first bar uses its open. | Row or time |
| `"renko"` | One brick per completed price step, with two steps required to reverse | Brick index |
| `"pnf"` | Point and Figure columns of rising Xs and falling Os | Column index |

```python
import numpy as np
from candle_maker import DataLoader, render, render_into

prices = np.array([[10, 14, 9, 13], [13, 15, 10, 11], [11, 16, 10, 15]])
plain = render(prices, 128, 256, plot_type="ohlc")
labeled = np.empty_like(plain)
render_into(prices, labeled, plot_type="ohlc", use_axis=True,
            axis_names=("Hour", "USDT"))

charts = DataLoader(
    "sample_data/BTCUSDT-1h.csv", plot_type="renko", brick_size=150,
    window_size=96, height=256, width=512, use_axis=True,
)
```

By default, `use_axis=False` draws only the chart. Set `use_axis=True`
for axis names, ticks and labels within the same image dimensions
(minimum 64 × 112). Names default to INDEX or TIME and PRICE or VALUE.
Renko and Point and Figure use BRICK and COLUMN respectively. Override
both names with `axis_names=(x_name, y_name)`. Each accepts 1–9 ASCII
letters, digits, spaces, dots or hyphens and displays in uppercase.
For time-based plots, supply `time_column` in a CSV or `time` in every
candle dictionary to show dates and times. Movement charts retain their
sequence indices because one row can generate zero or several marks.

### Chart colors

Use the same color keywords with `DataLoader`, `render()` and `render_into()`.
The examples below use two palettes on the same BTCUSDT window.

![Six chart types with light and dark backgrounds, matching axis labels and custom data colors](docs/assets/chart-colors.png)

| Keyword | Default | What it changes |
| --- | --- | --- |
| `background_color` | `#000000` | Entire canvas, including margins and hollow interiors |
| `up_color` | `#00FF00` | Rising candles, wicks, OHLC bars, upward bricks and Xs |
| `down_color` | `#FF0000` | Falling candles, wicks, OHLC bars, downward bricks and Os |
| `line_color` | Eight-color palette starting with `#48B9FF` | Line series and the dash for a window without a completed movement |
| `axis_color` | `#C8C8C8` | Axis lines, names, ticks, values, dates and times when `use_axis=True` |

Pass a name, `"#RGB"`, `"#RRGGBB"` or a tuple of three integers from 0 to
255. Supported names are `black`, `white`, `red`, `green`, `blue`, `yellow`,
`cyan`, `magenta`, `gray` (or `grey`), `orange` and `purple`. Names ignore
case. Each omitted color or `None` keeps its default. Set the foreground
and axis colors explicitly for contrast on light backgrounds.

```python
import numpy as np
from candle_maker import DataLoader, render, render_into

light = dict(
    background_color="white", up_color="#007F63", down_color="#C63443",
    line_color="#195BBC", axis_color=(38, 61, 85),
)
prices = np.array([[10, 14, 9, 13], [13, 15, 10, 11], [11, 16, 10, 15]])
image = render(prices, 128, 256, plot_type="hollow", use_axis=True, **light)
out = np.empty_like(image)
render_into(prices, out, plot_type="line", use_axis=False, **light)

loader = DataLoader(
    "sample_data/BTCUSDT-1h.csv", output_type="both", image_window="both",
    window_size=96, horizon=24, use_axis=True, reuse_buffer=True, **light,
)
```

The loader uses the same colors on both sides of each forecast and in
every split. Colors leave numeric values unchanged. Reused buffers are
cleared to the requested background on every batch. Color options require
image output, so omit them with `output_type="ts"`.

For multivariate lines, one color applies to every series. A tuple such as
`line_color=("#195BBC", (198, 52, 67))` cycles through series in selection
order. Only the colors relevant to the selected plot are drawn.

### Numeric line charts

Line charts also work on data without OHLC fields. Choose the plotted
columns independently of the numeric inputs and targets.

```python
from candle_maker import DataLoader

loader = DataLoader(
    "sample_data/ETTm1.csv", output_type="both", plot_type="line",
    line_columns=["HUFL", "OT"], image_window="lookback",
    window_size=96, horizon=24, target_columns="OT",
    time_column="date", use_axis=True, axis_names=("Time", "Value"),
    height=192, width=384,
)
for (X, chart), y in loader.split().train:
    print(X.shape, chart.shape, y.shape)  # (B,96,7) (B,192,384,3) (B,24,1)
    break
```

By default, the CSV line plot uses `close` if present, otherwise all
non-time columns in CSV order. Use `line_columns="OT"` to select one.
In memory, pass an array shaped `(N,)`, `(N,C)` or `(B,N,C)`. Four channels
default to the closing price at index 3. Other widths draw every channel.
Override either default with `line_indices=[0, 2]`, for example.
The eight default line colors cycle in selection order.

### Price movement charts

Renko and Point and Figure use closes and start at the first close of
each window. Set `brick_size` for Renko or `box_size` for Point and Figure
in price units. Point and Figure reverses after `reversal=3` boxes by
default. With no fixed size, one step is 1/16 of that window's closing
price range. A dash in the first line color means no step completed. Fixed sizes requiring
more than 4,096 levels from the first close raise a `ValueError`.

The loader still counts lookback, horizon and stride in **source rows**.
It computes thresholds, colors and scales separately for each side of
each sample. Horizon values never enter a lookback chart. Small images can
merge adjacent marks, so increase the resolution for dense charts.

## Stream forecast pairs

Give `DataLoader` a path to a UTF-8 CSV with a header. All modes
match column names ignoring case and surrounding whitespace. For example,
the first few lines of `prices.csv` might look like this.

```csv
open_time,open,high,low,close,volume
2024-01-02 09:30:00,10,14,9,13,120
2024-01-02 10:30:00,13,15,10,11,205
2024-01-02 11:30:00,11,16,10,15,167
```

To predict the next 12 closing prices from 64 rows of OHLC data, choose
`output_type="ts"`. The loader supplies observed future values for
training or evaluation. No model is fitted.

```python
from candle_maker import DataLoader

loader = DataLoader(
    "prices.csv",
    output_type="ts",
    window_size=64,     # lookback in rows
    horizon=12,         # future rows per target
    feature_columns=["open", "high", "low", "close"],
    target_columns=["close"],
    batch_size=256,
    stride=1,
)

for X, y in loader:
    print(X.shape, y.shape)  # (B, 64, 4), (B, 12, 1)
```

The first input uses rows 1–64 and its targets use rows 65–76. At stride 1
the second pair uses rows 2–65 and 66–77. For the three example rows,
set `window_size=2` and `horizon=1`. The first pair then contains two OHLC
rows and the single closing price 15.

- **Columns.** If the header contains open, high, low, and close, those four
  columns remain the default features in that order. Otherwise the loader
  selects non-time columns in CSV order. Targets default to the selected
  features. Supply one name or a sequence to override either selection.
  A column can appear on both sides. A single target keeps its final
  dimension of size 1.
  Forecast mode requires finite numbers in selected columns and applies
  no candle-specific price rules, normalization, or imputation.
- **Alignment.** `window_size` defaults to 64 and `horizon` to 1. Both count
  rows in file order. Optional `time_column` validates ISO timestamps without
  sorting or resampling. A missing hour does not insert a row. Use
  [`loader.split()`](#train-validation-and-test-splits) before training.
- **Batching.** With `N` rows, the number of complete pairs is
  `max(0, 1 + (N - window_size - horizon) // stride)`. A short final batch
  is returned unless `drop_last=True`. A partial horizon is never padded.
- **Storage.** Both arrays are C-contiguous and independent by default.
  `reuse_buffer=True` overwrites both buffers on the next step. Copy any
  arrays you retain or send to an asynchronous consumer. A new loop over
  the loader opens a fresh pass with separate buffers.

### Forecasting from ETTm1

The ETTm1 file has a `date` column and seven measurements at 15-minute
intervals. To use one day of history to predict the next day of `OT`, use
96 rows on each side.

```python
from candle_maker import DataLoader

loader = DataLoader(
    "sample_data/ETTm1.csv",
    output_type="ts",
    window_size=96,
    horizon=96,
    target_columns="OT",
    batch_size=256,
)

print(loader.resolve_columns())
# (('HUFL', 'HULL', 'MUFL', 'MULL', 'LUFL', 'LULL', 'OT'), ('OT',))
for X, y in loader:
    print(X.shape, y.shape)  # (B, 96, 7), (B, 96, 1)
```

| Forecast task | Column settings | Input → target channels |
| --- | --- | --- |
| All measurements | Omit both selections | 7 → 7 |
| Predict OT from all measurements, including past OT | `target_columns="OT"` | 7 → 1 |
| Predict OT from its own history | `feature_columns="OT"` | 1 → 1 |
| Predict OT from two other series | `feature_columns=["HUFL", "HULL"], target_columns="OT"` | 2 → 1 |

With automatic selection on a non-OHLC file, the loader treats `date`,
`datetime`, `time`, and `timestamp` as metadata. Set `time_column="date"`
to validate ISO timestamps as well. If you name a time column explicitly,
only that column is excluded automatically. Use `feature_columns` to skip
text metadata, select a subset, or include a numeric channel named `time`.
All selected values must be finite. A malformed value raises an error with
its line and column, so the set of channels stays constant across batches.

`resolve_columns()` reads the header on demand and returns the feature and
target names in array order. It does not populate the data cache.

On the local ETTm1 file the example produced 69,489 pairs. With
`reuse_buffer=True`, streaming delivered 1,155,391 pairs/s. Adding
`cache=True` delivered 1,102,729 pairs/s on the first pass and
**4,949,200 pairs/s** on repeat passes (4.28× streaming).
See [cache timings](docs/benchmarks/cache.md) and
[earlier ETTm1 comparisons with Python](docs/benchmarks/ettm1.md).

## Forecast with images

Set `image_window` to choose which rows to render. The default is
`"lookback"`. Use `"horizon"` to render only the future rows or `"both"`
to render two separate charts. The first item in each batch is always
the input **X**. The second item is the target **y**.

| `output_type` | `image_window` | X (lookback) | y (horizon) |
| --- | --- | --- | --- |
| `"ts"` | omit | `X_ts` | `y_ts` |
| `"image"` | `"lookback"` | `X_image` | `y_ts` |
| `"image"` | `"horizon"` | `X_ts` | `y_image` |
| `"image"` | `"both"` | `X_image` | `y_image` |
| `"both"` | `"lookback"` | `(X_ts, X_image)` | `y_ts` |
| `"both"` | `"horizon"` | `X_ts` | `(y_ts, y_image)` |
| `"both"` | `"both"` | `(X_ts, X_image)` | `(y_ts, y_image)` |

For `output_type="image"`, pass an explicit positive `horizon` to request
forecast pairs, including `horizon=1` for one step. Omit it for the original
[image-only stream](#stream-images-from-a-csv). For `"ts"` and `"both"`,
the horizon defaults to one row.

```python
from candle_maker import DataLoader

loader = DataLoader(
    "sample_data/BTCUSDT-1h.csv",
    output_type="both", image_window="both",
    window_size=96, horizon=24, time_column="open_time",
    feature_columns=["open", "high", "low", "close", "volume"],
    target_columns="close",
    batch_size=256, height=128, width=128, reuse_buffer=True,
)
train, validation, test = loader.split()
for (X_ts, X_image), (y_ts, y_image) in train:
    print(X_ts.shape, X_image.shape)  # (B, 96, 5), (B, 128, 128, 3)
    print(y_ts.shape, y_image.shape)  # (B, 24, 1), (B, 128, 128, 3)
```

In the first sample, rows 1–96 supply the numeric input and its chart.
Rows 97–120 supply the closing prices and target chart. Each chart uses
only its own OHLC values and timestamps for scaling and labels. Future
prices cannot change the input image. The target image belongs only in
**y**. A chart without axes does not encode the absolute price scale.

- All plot types except `"line"` require OHLC columns, even for a single
  numeric target. Rust parses shared columns once. Numeric arrays are `float64`
  and images are `uint8` RGB. With `reuse_buffer=True`, copy every array
  you retain before advancing the iterator.
- For image-producing forecasts with OHLC data, `loader.iter_ohlc()` and
  `loader.iter_ohlc("horizon")` provide separate passes over the aligned
  raw lookbacks and horizons. They yield arrays shaped `(B, rows, 4)`.
- All seven formats require `window_size + horizon` rows per sample.
  [Splitting](#train-validation-and-test-splits) keeps the entire sample
  inside a single partition, including when both sides are images.

## Stream images from a CSV

The default candlestick plot uses the `open`, `high`, `low`, and `close` columns from the
[same example CSV](#stream-forecast-pairs). Extra columns are fine.
The following loop uses 64 rows per image. To try it with just the three
rows above, set `window_size=2`.

```python
from candle_maker import DataLoader

loader = DataLoader(
    "prices.csv",
    output_type="image",  # optional, the default
    window_size=64,    # candles per image
    stride=1,          # rows between window starts
    batch_size=256,    # images per batch
    height=128,
    width=128,
    reuse_buffer=True,
)

for images in loader:
    # Consume this batch before requesting the next one.
    print(images.shape, images.dtype)  # (B, 128, 128, 3), uint8
```

By default the first two images use rows 1–64 and 2–65, counting data rows
from 1. Set `stride=64` for consecutive, non-overlapping 64-candle charts.
By default, Rust reads and validates each row once per pass, parses configured timestamps, and
carries overlapping rows across batch boundaries. The renderer reads windows
directly from that shared block. For example, 256 overlapping windows of 64
candles at stride 1 need just 319 source rows in the batch. Each new loop
over the loader reopens the file from the beginning.

- **Batch size.** Only complete windows produce images. A short final batch
  is returned unless `drop_last=True`. A file with a valid header and fewer
  rows than one window yields no batches.
- **Storage.** The default `reuse_buffer=False` gives each batch independent
  storage. With `reuse_buffer=True`, copy any images you keep before advancing
  the iterator. This includes images passed to asynchronous consumers.
- **Axes.** The default is `use_axis=False`. Set it to `True` for price and
  index labels. Add `time_column="open_time"` to replace indices with dates
  and times. Axes require height ≥ 64 and width ≥ 112.

To render dated images or read the underlying prices, use separate passes.

```python
dated = DataLoader(
    "prices.csv", window_size=2, use_axis=True, time_column="open_time",
)
for images in dated:
    print(images.shape)  # (2, 128, 128, 3) for the three example rows

for prices in dated.iter_ohlc():
    print(prices.shape, prices.dtype)  # (2, 2, 4) float64, no rendering
```

`iter_ohlc()` yields independent arrays shaped `(B, window_size, 4)` in
open, high, low, close order. The loader validates a selected time column
even with axes off. Use ISO calendar dates with a space or `T` before the
time. Either omit timezone offsets throughout the file or supply them on
every row. Timestamps with `Z` or numeric offsets display in UTC.

The loader skips blank lines and checks every data row, including rows in
stride gaps. Malformed prices, inconsistent OHLC, and invalid timestamps
raise `ValueError` with the path and line number when the reader reaches them.
Use comma-separated fields, double quotes for escaping, and decimal or
scientific notation for prices.

## Train, validation, and test splits

`loader.split()` divides the CSV chronologically **before** building windows.
The default is 70% training, 15% validation, and 15% test. A forecast's
lookback and entire horizon must fit in the same split. An image and its
underlying source window follow the same rule. Windows can overlap within a
split, but no source row is shared across splits.

```python
from candle_maker import DataLoader

series = DataLoader(
    "sample_data/ETTm1.csv", output_type="ts", time_column="date",
    window_size=96, horizon=96, target_columns="OT",
)
train, validation, test = series.split()
print(train.row_range, train.sample_count)  # range(0, 48776) 48585
for X, y in train:
    print(X.shape, y.shape)

charts = DataLoader(
    "sample_data/BTCUSDT-1h.csv", output_type="image",
    time_column="open_time", window_size=64,
)
splits = charts.split((0.8, 0.1, 0.1), gap=24)
for images in splits.validation:
    print(images.shape)
```

The result is a `DataSplits` tuple with three independent, reusable loaders.
The original loader still reads the whole file. For the candlestick example,
`splits.test.iter_ohlc()` returns the exact windows used for test images.

- Set `time_column` to reject duplicate or decreasing timestamps during
  splitting. Times with offsets are compared in UTC. Without `time_column`,
  the loader trusts file order, so supply a chronologically ordered CSV.
- `gap` leaves that many data rows unused at **each** boundary (default 0).
  After reserving both gaps, the loader rounds training and validation
  counts down and assigns the remainder to test. Ratios must be positive
  and sum to one.
- `row_range` is a zero-based Python range of CSV data records, excluding
  the header and blank lines. `sample_count` includes only emitted samples.
  Stride starts over at each split and `drop_last` applies independently.
  A split too short for a full sample yields no batches. Both properties
  are `None` on the original loader.

Rust scans the CSV once to count records, check its structure and any
configured timestamps, and save file positions for subsequent passes.
Numeric values are validated when each split streams or builds its own cache.
Keep the CSV unchanged
while using these loaders and call `split()` again after updating the file.
Fit any scalers or imputers on training data alone and ensure input features
use only information available at prediction time.

With the default ratios, stride 1, and no gaps, the local sample files
produced the following counts. The last column counts windows excluded
because they would cross a split boundary.

| Sample and window | Train | Validation | Test | Excluded |
| --- | ---: | ---: | ---: | ---: |
| ETTm1, 96 input rows and 96 OT targets | 48,585 | 10,261 | 10,261 | 382 |
| BTCUSDT-1h, 64 candles per image | 47,641 | 10,159 | 10,160 | 126 |

## Cache parsed rows

Set `cache=True` to parse a CSV once and reuse the same loader across epochs.
This works for all output modes, including image-only streams. Leave the
default `cache=False` for bounded memory, a single pass or a quick first batch.

```python
from candle_maker import DataLoader

loader = DataLoader(
    "sample_data/ETTm1.csv",
    output_type="ts", window_size=96, horizon=96, target_columns="OT",
    batch_size=256, cache=True,
)
train, validation, test = loader.split()
for epoch in range(3):
    pairs = sum(len(X) for X, y in train)
    print(epoch, pairs, train.cache_nbytes)

train.clear_cache()
```

- **First pass.** When you request the first batch, Rust reads and validates
  the entire selected partition. A bad row anywhere in it raises an error
  before the first batch. Splitting uses a separate index scan. Each split
  caches only its own rows when used, so training leaves the validation and
  test caches empty.
- **Later passes.** Iterators share read-only rows and have independent
  positions. Rust generates windows and images on demand. `reuse_buffer=True`
  independently opts into overwriting output arrays on the next step.
  Copy arrays you keep or pass to asynchronous consumers.
- **Memory.** Allow 8 bytes per retained row per distinct numeric column,
  plus any chart-specific column layout and timestamps. The cache skips
  stride gaps. Requesting `iter_ohlc()` on a line loader may add a separate
  OHLC cache. `cache_nbytes` reports reserved row storage, excluding output
  buffers and temporary allocations. `clear_cache()` releases the loader's
  reference. Active iterators keep their snapshot until they finish.
- **File changes.** Each new pass checks file identity, size and modification
  time. An unsplit loader rebuilds on a detected change. Recreate splits
  after editing the CSV. Keep files stable during use and clear the cache
  manually after edits that preserve all checked metadata.

## CSV streaming performance

With `reuse_buffer=True`, the updated renderer streamed **460,639 black
candlestick images/s**, up from 344,499 (+33.7%) on the same machine.
Both builds produced identical pixels. The run used 128 × 128 RGB images,
64-row windows, batches of 256 and no axes. Fresh buffers, the default,
measured 123,957 images/s. When reusing buffers, consume each batch before
advancing or copy any arrays you keep.

See the [throughput analysis](docs/benchmarks/throughput.md) for all six
plot types, numeric forecasts, paired images, thread counts and stage timings.

### Seven supervised configurations

The table shows **forecast pairs per second** for 68,149 hourly BTCUSDT
rows, a 96-row lookback and a 24-row horizon. Each pass produced 68,030
pairs with four OHLC columns, stride 1, batches of 256 and `reuse_buffer=True`.
Images were 128 × 128 black-background candlesticks without axes. Each pair
counts once, even when it includes two charts.

| `output_type` | `image_window` | Stream | First cached pass | Repeat cached pass | Repeat vs stream |
| --- | --- | ---: | ---: | ---: | ---: |
| `ts` | — | 1,797,861 | 1,751,162 | 18,128,281 | 10.08× |
| `image` | `lookback` | 365,316 | 366,401 | 484,046 | 1.33× |
| `image` | `horizon` | 408,472 | 414,056 | 527,479 | 1.29× |
| `image` | `both` | 154,638 | 146,860 | 164,308 | 1.06× |
| `both` | `lookback` | 334,827 | 351,067 | 401,709 | 1.20× |
| `both` | `horizon` | 300,986 | 307,550 | 363,096 | 1.21× |
| `both` | `both` | 132,388 | 126,674 | 139,624 | 1.05× |

The first cached pass includes loading and validating all rows. Subsequent
passes reuse **2.08 MiB** of parsed data. In the numeric benchmark a full
pass fell from 37.8 ms to 3.8 ms. The two-image cases still generate 136,060
charts per pass, so caching saves a smaller fraction of the work.

With independent arrays (the default `reuse_buffer=False`), repeated numeric
passes reached **3,813,223 pairs/s** versus 1,228,534 streaming (3.10×).
See [all results and raw timings](docs/benchmarks/cache.md) for both buffer
settings. Rates use six passes per case on an Intel Core i7-1165G7 running
Windows 11 with a warm file cache. They exclude training and device transfers.
Small differences can vary with system load.

### Plot type benchmarks

The palette comparison below predates the reusable background optimization.

Each configuration streamed 68,086 images from 68,149 hourly BTCUSDT rows
with a 64-row window, stride 1, batch size 256, 128 × 128 RGB output and
buffer reuse. The labeled runs include axis names, numeric ticks and
index labels. All runs omit timestamp parsing. Line uses close, and
Renko and Point and Figure use automatic sizing.

Rates are **images per second**. Default uses the original black background.
Light and dark use the [custom palettes](#chart-colors) shown above, with
white and `#1E1E2E` backgrounds respectively.

| `plot_type` | Plain default | Plain light | Plain dark | Labeled default | Labeled light | Labeled dark |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `"candle"` | 290,464 | 301,857 | 333,117 | 259,864 | 248,692 | 247,179 |
| `"line"` | 309,862 | 307,622 | 386,645 | 312,670 | 296,963 | 348,744 |
| `"ohlc"` | 301,088 | 307,283 | 393,679 | 290,623 | 296,958 | 314,631 |
| `"hollow"` | 303,843 | 302,611 | 341,451 | 264,298 | 253,698 | 266,452 |
| `"renko"` | 318,554 | 313,357 | 392,314 | 305,297 | 299,097 | 340,181 |
| `"pnf"` | 298,712 | 302,886 | 362,900 | 277,002 | 293,791 | 330,269 |

Before timing, the [benchmark](examples/benchmark_plot_types.py) verified
every streamed image against `render()` applied to independent NumPy
windows. Both paths use the same Rust drawing code. The rates above are
the image count divided by the median of five full CSV passes, with test
order rotated between rounds. Measurements include CSV reading, validation,
windowing and drawing on an Intel Core i7-1165G7 running Windows 11 with
Python 3.12.3 and NumPy 2.4.6. Axes reduce the available drawing area.
Results vary with the hardware and system load. The [color benchmark data](docs/benchmarks/colors.json)
includes the palettes and per-pass times for all 36 configurations.
The [earlier default-only run](docs/benchmarks/plot-types.json) is also available.

### Earlier comparison with Python

On 68,149 hourly BTCUSDT rows, each pass produced **68,030 forecast pairs**
with a 96-row lookback and a 24-row horizon. All numeric outputs used the
four OHLC columns. Images were 128 × 128 RGB with axes off. The table shows
median pairs per second at batch size 256 and stride 1. Speedup compares
the two loaders with buffer reuse enabled.

| `output_type` | `image_window` | Rust fresh | Rust reused | Python reused | Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| `"ts"` | — | 1,460,997 | 1,758,376 | 381,414 | 4.61× |
| `"image"` | `"lookback"` | 109,725 | 294,485 | 146,860 | 2.01× |
| `"image"` | `"horizon"` | 115,988 | 359,677 | 201,105 | 1.79× |
| `"image"` | `"both"` | 48,251 | 146,434 | 108,317 | 1.35× |
| `"both"` | `"lookback"` | 91,767 | 272,939 | 149,559 | 1.82× |
| `"both"` | `"horizon"` | 102,183 | 320,619 | 173,135 | 1.85× |
| `"both"` | `"both"` | 54,963 | 150,132 | 109,381 | 1.37× |

The Python reference streams CSV rows with Python and NumPy, then uses
the same Rust renderer for each requested chart. Every numeric value and
pixel matched before timing six alternating passes per loader. The rates
include reading the CSV and generating both sides of each pair. A pair
with two images counts once. See [method and raw results](docs/benchmarks/multimodal.md).

### Earlier forecast and standalone image measurements

The 64-row OHLC lookback and 12-row close horizon produced **68,074 pairs**
from 68,149 hourly BTCUSDT rows. With buffer reuse, the median pass took
**36.4 ms** in Rust and 161.7 ms with Python's CSV reader and NumPy windows.

| Output | Buffer | Python loader/s | Rust loader/s | Speedup |
| --- | --- | ---: | ---: | ---: |
| 64 OHLC → 12 closes | Reused | 421,063 | 1,872,451 | **4.45×** |
| 64 OHLC → 12 closes | Fresh | 391,331 | 1,397,813 | 3.57× |
| 64 OHLC → 24 OHLC | Reused | 438,749 | 1,898,622 | 4.33× |
| 256 OHLC → 48 closes | Reused | 391,395 | 1,282,122 | 3.28× |
| 128 × 128 RGB, axes off | Reused | 140,377 | 288,524 | 2.06× |
| 128 × 128 RGB, axes off | Fresh | 70,717 | 105,638 | 1.49× |

Rates are forecast pairs or images per second. Both image paths use the
same Rust renderer. Each comparison verifies all outputs before timing
six alternating passes per loader with a warm file cache. Each pass includes
opening the file, parsing, validation, windowing, and output generation.
Measurements used an Intel Core i7-1165G7, Windows 11, Python 3.12.3,
stride 1, and batch size 256.

See [all nine configurations and raw timings](docs/benchmarks/forecast.md)
and the [earlier image and datetime results](docs/benchmarks/streaming.md).

## Render in-memory data

```python
import numpy as np
from candle_maker import render, render_into

# Two samples, three candles each. Columns: open, high, low, close.
ohlc = np.array([
    [[10, 14, 9, 13], [13, 15, 10, 11], [11, 16, 10, 15]],
    [[20, 23, 18, 19], [19, 24, 17, 22], [22, 25, 20, 21]],
], dtype=np.float64)

images = render(ohlc, height=256, width=512)
assert images.shape == (2, 256, 512, 3)
assert images.dtype == np.uint8

# Add price ticks and candle indices; the image dimensions stay the same.
with_axis = render(ohlc, height=256, width=512, use_axis=True)

# For repeated batches with fixed B/H/W, allocate once.
out = np.empty((2, 256, 512, 3), dtype=np.uint8)
render_into(ohlc, out, use_axis=True)  # Returns out; H/W come from its shape.
# Consume out before rendering the next batch into it.
```

Input may be numeric array-like data; a single `(N, 4)` sample also works.
Use contiguous `float64` input to avoid conversion overhead. Output is always
C-contiguous RGB. The [default colors](#chart-colors) for candles are black
for the background, green for `close >= open` and red otherwise.
Each sample scales independently using its
lowest low and highest high, with approximately 5% vertical padding.

Both functions also accept a **list of candle dictionaries** for one trajectory,
or a nested list for a batch with the same number of candles per sample:

```python
from datetime import datetime

candles = [
    {"open": 10, "high": 14, "low": 9, "close": 13, "time": datetime(2024, 1, 1, 9, 30)},
    {"open": 13, "high": 15, "low": 10, "close": 11, "time": datetime(2024, 1, 1, 10, 30)},
]
dated_images = render(candles, height=256, width=512, use_axis=True)
dated_out = np.empty_like(dated_images)
render_into(candles, dated_out, use_axis=True)
```

`open`, `high`, `low`, and `close` are required numeric keys; extra keys are
ignored. Optional `time` must be a Python `datetime`, supplied for all or no
candles within each sample. With axes enabled, timestamps produce date/time
labels; without them, labels remain candle indices. Naive datetimes display as
supplied; aware datetimes display in UTC. Input order and equal candle spacing
are preserved. See [datetime rules and input benchmarks](docs/dictionary-input.md).

Both functions default to **`use_axis=False`**, preserving the original pixels.
For candlesticks, set **`use_axis=True`** for axis names, price ticks and zero-based candle
indices along the bottom, or date/time labels for timestamped dictionaries.
The Rust engine draws a built-in 5x7 bitmap font; no font files or
extra Python packages are needed. Labels use compact decimal/scientific notation.
Axis mode requires **H >= 64, W >= 112** and reserves 64/8/8/22 pixels for
left/right/top/bottom margins (32 bottom pixels for date/time labels) within the
requested image dimensions. The entire
trajectory fits in the remaining plot area; small images have denser candles.

Values must be finite. OHLC charts require `low <= open/close <= high`. At least one
candle and positive image dimensions are required; empty batches are supported.
When there are more candles than image columns, candles can overlap.

`render()` returns independent storage. `render_into()` clears and overwrites
its writable, C-contiguous `uint8` output on every call; consume or copy the
previous images first. Invalid OHLC leaves that buffer unchanged. Input/output
must not overlap or be accessed concurrently during rendering. Output memory
is `B * H * W * 3` bytes, so split large jobs into batches.

To save a preview, install Pillow and use
`Image.fromarray(images[0]).save("chart.png")` after `from PIL import Image`.

## Similar charts, faster generation

The same 64-candle BTC trajectory, rendered at **256 x 512 (H x W)**,
first without axes:

![Rust and mplfinance renders of the same OHLC trajectory](docs/assets/mplfinance-comparison.png)

And with `use_axis=True`:

![Rust and mplfinance renders with price and candle-index axes](docs/assets/mplfinance-comparison-axes.png)

Timestamped dictionaries use date/time labels instead:

![Rust and mplfinance renders with datetime axes](docs/assets/mplfinance-comparison-datetime.png)

Left: candle-maker. Center: mplfinance with fresh figures. Right: mplfinance
with a reused figure/canvas. Appearance is closely matched; the renderers
are **not pixel-identical**, including differences in font and tick rasterization.

Earlier array-only throughput in **images/second**, batch size 256, median of five rounds:

| Axes | Image H x W | Output mode | mplfinance | candle-maker | Speedup |
| --- | --- | --- | ---: | ---: | ---: |
| Off | 128 x 128 | Fresh | 53 | 118,921 | 2,225x |
| Off | 128 x 128 | Reused | 177 | 352,259 | 1,990x |
| Off | 256 x 512 | Fresh | 53 | 21,067 | 396x |
| Off | 256 x 512 | Reused | 150 | 39,108 | 260x |
| On | 128 x 128 | Fresh | 31 | 105,200 | 3,388x |
| On | 128 x 128 | Reused | 63 | 318,457 | 5,023x |
| On | 256 x 512 | Fresh | 26 | 20,978 | 810x |
| On | 256 x 512 | Reused | 52 | 39,258 | 760x |

Measured on an Intel Core i7-1165G7, Windows 11, Python 3.12.3; 256 distinct
windows of 64 candles, matched colors/dimensions/padding, antialiasing disabled.
Both engines produce actual contiguous RGB batches. Reused modes preallocate
output; mplfinance also retains its figure, axes, and canvas. Rust uses Rayon
workers; mplfinance runs in one process. With axes and one Rust worker, reused
output at 256 x 512 was still about **683x** faster than mplfinance.

These numbers describe this OHLC-to-RGB pipeline, not general Rust/Python
performance or training speed. Imports, data preparation, PNG encoding, and
disk I/O are excluded. Hardware, resolution, and batch size affect throughput.
See [benchmark details, versions, and raw timings](docs/benchmarks/README.md).

Current input-format comparison, **axes on and output reused**, with the same
256 samples, 64 candles, batch size 256, and five-round medians:

| Input | Image H x W | mplfinance/s | candle-maker/s | Speedup |
| --- | --- | ---: | ---: | ---: |
| NumPy | 128 x 128 | 64.2 | 353,030 | 5,499x |
| NumPy | 256 x 512 | 50.9 | 40,490 | 795x |
| Dictionaries | 128 x 128 | 60.1 | 5,867 | 98x |
| Dictionaries | 256 x 512 | 49.7 | 5,124 | 103x |
| Dictionaries + datetime | 128 x 128 | 57.1 | 5,158 | 90x |
| Dictionaries + datetime | 256 x 512 | 34.7 | 4,245 | 122x |

Dictionary timings include validation and conversion on every call in both
engines; records are constructed before timing. The array control uses prebuilt
DataFrames. Numeric arrays remain the fast path.
[Full fresh/reused results and method](docs/dictionary-input.md).

## Where the speed comes from

- **Direct rasterization:** Rust draws bodies, wicks, and optional bitmap labels
  into RGB memory, avoiding general plotting objects, text layout, and an
  RGBA-to-RGB copy.
- **Batching and parallelism:** one Python call handles many samples; Rayon
  distributes larger batches across CPU workers.
- **Less memory work:** `render()` transfers its pixel allocation to NumPy
  without another pixel copy. `render_into()` reuses storage between batches.
- **Optional row cache.** Rust shares parsed columns across passes, keeping
  memory proportional to retained rows even for heavily overlapping windows.
- **Cached geometry and release builds:** candle positions are cached per
  calling thread for up to 4,096 candles; thin LTO optimizes the native code.

`render()` snapshots input and releases the Python GIL while Rust works.
`render_into()` retains the GIL while borrowing caller-owned memory; its Rust
workers still draw in parallel. Reusing memory accelerates image generation;
the effect on training depends on the rest of your pipeline.

## Develop and benchmark

Inside the activated environment, with Rust available:

```sh
python -m pip install ".[dev]"
maturin develop --release --locked
python -m pytest
cargo test --locked
python examples/benchmark.py
```

For the mplfinance comparison:

```sh
python -m pip install ".[benchmark]"
python examples/benchmark_mplfinance.py --csv path/to/prices.csv
python examples/benchmark_mplfinance.py --csv path/to/prices.csv --use-axis
python examples/benchmark_mplfinance.py --csv path/to/prices.csv --use-axis --input-format dict-time
```

The comparison CSV needs a header, then timestamp/open/high/low/close as its
first five columns. Both engines receive the same axis setting. Results and
previews go to ignored `output/mplfinance_comparison/` or `output/mplfinance_axes/`.
`--input-format dict` benchmarks dictionaries without timestamps; `dict-time`
uses ISO-format timestamps from the CSV's first column. Dictionary modes time
input conversion in both engines and use separate output directories.
Use `--rayon-threads 1 --engines rust rust_reuse` for the single-worker control.
`examples/benchmark_batch_sizes.py` sweeps batch sizes and supports `--reuse-output`.

Save PNG previews with Pillow or benchmark complete CSV passes.

```sh
python examples/render_csv.py path/to/prices.csv --use-axis --time-column open_time
python examples/render_csv.py path/to/prices.csv --plot-type pnf --box-size 150 --reversal 2 --use-axis
python examples/render_csv.py path/to/prices.csv --plot-type hollow --background-color white --up-color "#007F63" --down-color "#C63443" --axis-color "#263D55" --use-axis
python examples/benchmark_plot_types.py path/to/prices.csv --json output/plot-types.json
python examples/benchmark_plot_types.py path/to/prices.csv --colors --json output/colors.json
python examples/benchmark_csv.py path/to/prices.csv --reuse-buffer --compare-python --repeats 6
python examples/benchmark_csv.py path/to/prices.csv --output-type ts --horizon 12 --targets close --reuse-buffer --compare-python --repeats 6
python examples/benchmark_multimodal.py path/to/prices.csv --reuse-buffer --repeats 6
python examples/benchmark_cache.py path/to/prices.csv --json output/cache.json
python examples/benchmark_cache.py path/to/prices.csv --fresh-buffers --json output/cache-fresh.json
python examples/benchmark_cache.py sample_data/ETTm1.csv --ts-target OT --horizon 96
```

The preview uses non-overlapping windows by default. Pass `--stride 1` for
the loader's sliding windows. The benchmark checks each batch against the
Python reference, then alternates timed passes. Omit `--reuse-buffer` to
measure independent output batches. For `benchmark_csv.py`, omit
`--compare-python` to time Rust alone. The multimodal benchmark always
checks all seven configurations against the Python reference. The cache
benchmark compares both cached passes against streaming and rotates the
order of the three measurements. It defaults to reusable output buffers.

Datasets in `sample_data/`, build products, and local toolchains are intentionally
ignored. The in-memory example and synthetic benchmark need no dataset.
`scripts/use-local-rust.ps1` is an optional helper for a toolchain
already installed in `.tools/`; normal Rust installations do not need it.

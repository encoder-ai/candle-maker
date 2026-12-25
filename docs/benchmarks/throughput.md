# Throughput with reusable image buffers

For 128 × 128 candlesticks, streaming with `reuse_buffer=True` went from
344,499 to **460,639 images/s** (+33.7%). Black stays exactly `#000000`.
The same run measured 451,863 images/s with a dark navy background.
Small differences between colors varied between runs.

The renderer chooses how to clear the output once per batch. For reused
RGB images over 48 bytes and up to 64 KiB, it writes 16 pixels and doubles
the initialized region with bulk copies. It uses this strategy for grayscale
backgrounds when the batch fits in 16 MiB of image data, counting both sides
of a paired forecast. Larger grayscale outputs keep the single-byte fill.
The extra reads from copying slowed down larger batches in preliminary trials.
These thresholds are empirical and may vary in effectiveness across hardware.
Fresh black images already have zeroed storage and skip the clear.

## Complete CSV passes

The baseline is the release build of `b0cd627`. Both packages streamed the
same 68,149 BTCUSDT hourly rows on an Intel Core i7-1165G7 with Windows 11,
Python 3.12.3, NumPy 2.4.6 and the default Rayon thread pool. The benchmark
checked every batch for equal values and dtypes before timing. Each rate
is the sample count divided by the median time of six full passes, alternating
which package ran first. This tests a warm file cache and excludes model work.

Unless a row says otherwise, the loader rendered 68,086 black candlesticks
with a 64-row lookback, stride 1, batches of 256, 128 × 128 RGB, buffer reuse,
no axes and no timestamp parsing. The last two rows count **forecast pairs/s**
for 68,030 OHLC samples with a 96-row lookback and 24-row horizon.
The final row includes two charts per pair. All other rows count **images/s**.

| Case | Baseline | Updated | Change |
| --- | ---: | ---: | ---: |
| Candlestick | 344,499 | 460,639 | +33.7% |
| OHLC | 470,910 | 488,105 | +3.7% |
| Line | 355,022 | 489,261 | +37.8% |
| Hollow | 353,742 | 449,490 | +27.1% |
| Renko | 330,959 | 445,469 | +34.6% |
| Point and Figure | 321,189 | 453,079 | +41.1% |
| Fresh buffers | 123,659 | 123,957 | +0.2% |
| Axes on | 323,743 | 361,333 | +11.6% |
| White background | 340,273 | 450,941 | +32.5% |
| Dark RGB `#1E1E2E` | 433,468 | 451,863 | +4.2% |
| 64 × 64 | 571,989 | 609,117 | +6.5% |
| 256 × 256 | 85,362 | 84,539 | -1.0% |
| Batch 64 | 284,848 | 287,258 | +0.8% |
| Batch 512 | 302,805 | 305,628 | +0.9% |
| Numeric forecast | 1,678,332 | 1,652,357 | -1.5% |
| Numeric + both images | 150,053 | 153,429 | +2.2% |

Small changes also appeared in controls such as numeric forecasts, where the
renderer never runs. Treat differences of a few percent as inconclusive.
See [per-pass times and settings](background-throughput.json).

## Where the time goes

The table shows median milliseconds per full pass in separate runs of the
updated native calls. Advance includes reading, parsing, validation and
rolling window maintenance. Numeric writes the requested windows. Image
times include clearing and drawing. The timers include Python-to-Rust calls
and exclude iterator setup and allocation of NumPy output buffers. These
medians need not sum to the separately timed public iterator duration.

| Case | Advance | Numeric | Lookback image | Horizon image |
| --- | ---: | ---: | ---: | ---: |
| 64 × 64 | 38.9 | — | 71.2 | — |
| 128 × 128 | 41.6 | — | 110.3 | — |
| 128 × 128 with axes | 41.5 | — | 139.4 | — |
| 256 × 256 | 51.8 | — | 762.8 | — |
| Numeric forecast | 32.3 | 3.9 | — | — |
| Numeric + both images | 52.9 | 12.2 | 190.9 | 189.9 |

Two additional checks help separate rendering from other costs.

- **Direct NumPy rendering.** Repeating the first 256 dense float64 windows
  from the CSV, `render_into()` went from 425,556 to 528,316 images/s (+24.1%).
  Fresh `render()` measured 121,903 and 125,271 images/s respectively.
  Each result uses the median of six alternating rounds of 128 calls after
  one warmup round. Both APIs matched the baseline pixels.
- **Worker count.** In a separate CSV sweep, 1, 2, 4 and 8 Rayon workers
  delivered 124k, 231k, 321k and 399k images/s respectively. Each setting
  ran in a new process with `RAYON_NUM_THREADS` set before import, one warmup
  pass and two measured passes, repeated in reverse order. Absolute rates
  varied across runs. Benchmark alongside the training process before
  choosing a thread count.

## Tuning and next experiments

1. **Image batches.** Reuse was 3.7× as fast as fresh allocation on the
   128 × 128 stream. Consume each batch before advancing or copy what you
   keep. Batch 256 outperformed 64 and 512 here. For asynchronous consumers,
   benchmark a bounded pool that recycles storage only after consumers release
   it. Keep independent arrays as the safe default.
2. **Numeric forecasts.** Advance accounted for 89% of the measured native
   time. Profile the byte-wise CSV reader and number conversion separately.
   The subsequent [parsed row cache benchmark](cache.md) measures the
   effect of keeping parsed rows across epochs with file change detection.
   Streaming remains available for files larger than memory.
3. **Images and paired forecasts.** Drawing took 73% at 128 × 128 and 94%
   at 256 × 256. Each 128 × 128 RGB chart writes at least 48 KiB. Doubling
   both dimensions quadruples that output. For paired forecasts the two
   renders took 85% together, with similar timings despite the 96 vs 24
   input lengths. Measure memory traffic and worker scheduling separately
   before combining the two render calls or changing the output format.
4. **Overlap reading and rendering.** At 128 × 128, perfect overlap of
   41.6 ms of advance with 110.3 ms of drawing would give at most about
   1.38× for those two stages at unchanged speeds. Test one batch of
   read-ahead and measure contention, peak memory and split boundaries.

## Reproduce the CSV comparison

Install the current release build and unpack the baseline wheel separately.
Point `--baseline-package` at its extracted package directory containing
`__init__.py`. Omit this option to profile only the installed version.

```sh
python examples/profile_throughput.py sample_data/BTCUSDT-1h.csv --baseline-package target/color-wheel/unpacked/candle_maker --repeats 6 --json throughput.json
```

The [benchmark script](../../examples/profile_throughput.py) uses the public
iterator for end-to-end timing and private stream methods for the stage breakdown.
The local CSV and release builds are excluded from Git.

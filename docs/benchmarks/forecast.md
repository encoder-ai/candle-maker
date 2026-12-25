# Time-series loader benchmarks

Each timed pass opens the same 68,149-row BTCUSDT hourly CSV and streams
complete batches until EOF. Each forecast sample includes both its input
history and its observed future targets. The image controls use the same CSV,
64 candles, 128 × 128 RGB output, and no axes.

## Forecast pairs per second

Links open the settings and individual timings. The number of pairs varies
with lookback and horizon. All runs used stride 1 and batch size 256.

| Lookback → horizon | Buffer | Pairs/pass | Python/s | Rust/s | Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| [64 OHLC → 1 OHLC](forecast-ohlc-1.json) | Reused | 68,085 | 431,471 | 1,842,722 | 4.27× |
| [64 OHLC → 12 closes](forecast-close-12.json) | Reused | 68,074 | 421,063 | 1,872,451 | 4.45× |
| [64 OHLC → 12 closes](forecast-close-12-fresh.json) | Fresh | 68,074 | 391,331 | 1,397,813 | 3.57× |
| [64 OHLC → 24 OHLC](forecast-ohlc-24.json) | Reused | 68,062 | 438,749 | 1,898,622 | 4.33× |
| [64 closes → 24 closes](forecast-single-24.json) | Reused | 68,062 | 552,657 | 2,184,709 | 3.95× |
| [256 OHLC → 48 closes](forecast-long.json) | Reused | 67,846 | 391,395 | 1,282,122 | 3.28× |
| [64 OHLC → 12 volume and close](forecast-separate.json) | Reused | 68,074 | 343,471 | 1,451,973 | 4.23× |

The last case reads a target-only column (volume) and a column shared with
the lookback (close). A 64-to-12 sample spans 76 rows. Rust packs 331
unique source rows per full batch at stride 1, then writes two contiguous
arrays. Their shapes are `(256, 64, 4)` and `(256, 12, 2)` in that case.

## Images per second

| Output | Buffer | Images/pass | Python/s | Rust/s | Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| [128 × 128 RGB](forecast-image.json) | Reused | 68,086 | 140,377 | 288,524 | 2.06× |
| [128 × 128 RGB](forecast-image-fresh.json) | Fresh | 68,086 | 70,717 | 105,638 | 1.49× |

Both paths use the same native renderer. These rows compare loaders in
the current release build. The [older image measurements](streaming.md)
were taken in another run and include additional resolutions and axis modes.

## Method

- Windows 11, Intel Core i7-1165G7, Python 3.12.3, NumPy 2.4.6, release
  extension. Local file SHA-256
  `22619f34f68e5c54f397b3e5d4b716d80886dbdba38f1ed981341dd47ce83f9e`.
- The [forecast reference](../../examples/_python_forecast.py) streams with
  Python's `csv.reader`, converts selected columns to finite NumPy float64
  values, and uses `sliding_window_view` to populate contiguous arrays.
  Both approaches follow the same buffer policy and retain the overlap
  across batches. Image runs use the [original Python loop](../../examples/_python_csv.py).
- Before timing, compare every corresponding array for shape, dtype, and
  exact values, including the final partial batch. All nine configurations
  matched. This step warms the file cache and the renderer.
- Run six passes per loader, alternating which goes first. Divide the number
  of samples by the median elapsed seconds. Speedup is the ratio of rates.
  Timing includes file open, reading, parsing, validation, window assembly,
  output allocation or reuse, rendering where applicable, and batch disposal.
  Imports, equality checks, model training, device transfers and disk writes
  are excluded. Results depend on hardware, file layout, and cache state.

## Reproduce

Build the release extension as described in the [README](../../README.md).
For the 64-to-12 close comparison, run the following from the repository root.

```sh
python examples/benchmark_csv.py sample_data/BTCUSDT-1h.csv --output-type ts --horizon 12 --targets close --reuse-buffer --compare-python --repeats 6
```

Keep `--compare-python --repeats 6` and the path, then use these options to
repeat each configuration. Add `--json output.json` to save a report.

| Report | Options |
| --- | --- |
| ohlc-1 | `--output-type ts --reuse-buffer` |
| close-12 | `--output-type ts --horizon 12 --targets close --reuse-buffer` |
| close-12-fresh | `--output-type ts --horizon 12 --targets close` |
| ohlc-24 | `--output-type ts --horizon 24 --reuse-buffer` |
| single-24 | `--output-type ts --features close --horizon 24 --reuse-buffer` |
| long | `--output-type ts --window-size 256 --horizon 48 --targets close --reuse-buffer` |
| separate | `--output-type ts --features open high low close --targets volume close --horizon 12 --reuse-buffer` |
| image | `--output-type image --reuse-buffer` |
| image-fresh | `--output-type image` |

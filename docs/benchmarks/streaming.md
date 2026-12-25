# CSV streaming benchmarks

The Rust loader reads 68,149 hourly BTCUSDT records and produces 68,086
overlapping 64-candle windows. Each pass starts at the first row and ends at
EOF. Stride is 1, batch size is 256, and the final batch contains 246 windows.

## Results

Image rates include CSV reading, validation, windowing, optional timestamp
processing, RGB rendering and batch disposal. The last row measures
`iter_ohlc()` in windows per second. Links open the raw timings and settings.

| Output | Axes | Buffer | Python loader/s | Rust loader/s | Speedup |
| --- | --- | --- | ---: | ---: | ---: |
| [128 × 128](stream-reuse.json) | Off | Reused | 181,366 | 350,238 | 1.93× |
| [128 × 128](stream-fresh.json) | Off | Fresh | 87,565 | 118,840 | 1.36× |
| [128 × 128](stream-index.json) | Index | Reused | 169,543 | 316,720 | 1.87× |
| [128 × 128](stream-time.json) | Date/time | Reused | 61,589 | 293,423 | 4.76× |
| [256 × 512](stream-large.json) | Off | Reused | 36,050 | 39,718 | 1.10× |
| [Raw OHLC](stream-ohlc.json) | Off | Fresh | 377,460 | 1,608,666 | 4.26× |

At 128 × 128 with reuse and axes off, the median pass fell from 375.4 ms
to 194.4 ms. The same change saved about 174 ms per pass at 256 × 512,
where writing eight times as many RGB bytes per image takes a larger share
of the total. The datetime case also moves label selection and formatting
out of the Python loop.

## Measurement method

- Windows 11, Intel Core i7-1165G7, Python 3.12.3, NumPy 2.4.6, release
  extension, default Rayon workers. Input file SHA-256
  `22619f34f68e5c54f397b3e5d4b716d80886dbdba38f1ed981341dd47ce83f9e`.
- Both loaders use the same Rust rendering engine in the same process.
  [The Python reference](../../examples/_python_csv.py) preserves the
  previous CSV parser, NumPy window construction, datetime adapter, and
  calls to the dense rendering functions. It is only used for benchmarking.
- Rust keeps one copy of each required row and renders overlapping slices.
  Only the raw OHLC API materializes a contiguous array of all windows.
- Before timing, compare the dtype, shape, and exact values of every
  corresponding batch. This warms the worker pool and OS file cache.
  Each timed pass reopens the file and allocates its own output storage.
  Reuse applies within one pass.
- Alternate which loader runs first across six rounds. Divide the sample
  count by each loader's median elapsed seconds. The ratio of those rates
  is the speedup. Imports, correctness checks, saving images, and model
  training are outside the timer. Cold disk reads and other hardware can
  produce different rates.

## Reproduce

Build the release extension as described in the [README](../../README.md).
Run from the repository root with your own CSV or the local sample file.

```sh
python examples/benchmark_csv.py sample_data/BTCUSDT-1h.csv --compare-python --repeats 6 --reuse-buffer
```

For the other rows, keep `--compare-python --repeats 6` and use the flags below.
Add `--json output.json` to save a report.

| Mode | Additional flags |
| --- | --- |
| Fresh | None |
| Index | `--reuse-buffer --use-axis` |
| Date/time | `--reuse-buffer --use-axis --time-column open_time` |
| Large | `--reuse-buffer --height 256 --width 512` |
| Raw OHLC | `--ohlc-only` |

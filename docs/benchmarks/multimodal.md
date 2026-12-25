# Supervised time series and image streaming

The [seven output formats](../../README.md#forecast-with-images) were
measured on the same 68,149-row BTCUSDT hourly file. A 96-row lookback,
24-row horizon and stride 1 yield 68,030 pairs per pass. Each pair counts
once, even when it contains two images. Batches hold up to 256 samples,
including a final batch of 190.

## Reused output buffers

| Output | Image window | Rust ms/pass | Rust pairs/s | Python pairs/s | Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| `ts` | — | 38.7 | 1,758,376 | 381,414 | 4.61× |
| `image` | `lookback` | 231.0 | 294,485 | 146,860 | 2.01× |
| `image` | `horizon` | 189.1 | 359,677 | 201,105 | 1.79× |
| `image` | `both` | 464.6 | 146,434 | 108,317 | 1.35× |
| `both` | `lookback` | 249.2 | 272,939 | 149,559 | 1.82× |
| `both` | `horizon` | 212.2 | 320,619 | 173,135 | 1.85× |
| `both` | `both` | 453.1 | 150,132 | 109,381 | 1.37× |

## Fresh output buffers

| Output | Image window | Rust ms/pass | Rust pairs/s | Python pairs/s | Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| `ts` | — | 46.6 | 1,460,997 | 364,673 | 4.01× |
| `image` | `lookback` | 620.0 | 109,725 | 83,036 | 1.32× |
| `image` | `horizon` | 586.5 | 115,988 | 84,819 | 1.37× |
| `image` | `both` | 1409.9 | 48,251 | 37,151 | 1.30× |
| `both` | `lookback` | 741.3 | 91,767 | 68,340 | 1.34× |
| `both` | `horizon` | 665.8 | 102,183 | 78,286 | 1.31× |
| `both` | `both` | 1237.7 | 54,963 | 46,223 | 1.19× |

The largest output contains two OHLC arrays and two RGB images. Reusing
the four buffers raised its throughput from 54,963 to 150,132 pairs/s
on this machine. Each 256-sample RGB buffer alone occupies 12 MiB.
Copy outputs you retain across iterations. The benchmark consumes them
immediately and includes no downstream copy or training step.

## Method

- Windows 11, Intel Core i7-1165G7 with 8 logical processors, CPython 3.12.3,
  NumPy 2.4.6, release build, default Rayon worker count.
- Both numeric sides use open, high, low and close in that order. Each
  image is 128 × 128 RGB. Timestamp parsing and axes are disabled.
- The [Python reference](../../examples/_python_forecast.py) reads the CSV
  with `csv.reader` and creates dense OHLC pairs with NumPy. The
  [benchmark](../../examples/benchmark_multimodal.py) renders requested
  sides using the same Rust `render` or `render_into` API as an application
  with in-memory arrays. That includes creating intermediate numeric
  windows for image-only sides. The Rust loader renders directly from
  its rolling batch and only emits the requested numeric arrays.
- Before timing each configuration, compare the complete output structure,
  dtype, shape, numeric values and pixels batch by batch. The verification
  pass warms the file cache. Time six full passes per loader, reversing
  execution order each round. Divide the pair count by the median duration.
  Speedup compares the two loaders within the same row.
- Timings cover opening the CSV, parsing, windowing, output allocation
  and rendering. The benchmark uses the full file without split planning.
  Results vary with CPU and system load. Small differences between separately
  timed configurations can be within run-to-run variation.

## Reproduce

Run from the repository root in an environment with the release extension
and NumPy installed. Supply a local OHLC CSV to replace the ignored sample
file if needed.

```sh
python examples/benchmark_multimodal.py sample_data/BTCUSDT-1h.csv --repeats 6 --reuse-buffer --json output/reuse.json
python examples/benchmark_multimodal.py sample_data/BTCUSDT-1h.csv --repeats 6 --json output/fresh.json
```

[Raw reused-buffer results](multimodal-reuse.json) and
[raw fresh-buffer results](multimodal-fresh.json) include settings and
all individual timings.

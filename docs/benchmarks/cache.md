# Parsed row cache performance

Repeated numeric forecast passes benefited most. With reusable output arrays,
the BTCUSDT run took 37.8 ms per streaming pass, 38.8 ms including the initial
cache build and 3.8 ms per subsequent pass. With two charts per sample,
drawing still dominates. In particular, the 1.01× result with independent
arrays is within the observed timing variation.

## BTCUSDT hourly candles

Each pass used 68,149 rows with open, high, low and close as both features
and targets. A 96-row lookback and 24-row horizon produced 68,030 pairs at
stride 1. Batches held up to 256 samples. Charts were 128 × 128 RGB
candlesticks on black without axes. Timestamp parsing was disabled.
All seven configurations cached 2,180,768 bytes per loader, exactly four
float64 values per source row. No individual windows or pixels were cached.

Rates are **pairs per second**. Each pair counts once regardless of how
many arrays or images it contains. The speedup compares the repeat cached
rate against the corresponding uncached rate.

### Reusable output arrays

| `output_type` | `image_window` | Stream | First cached pass | Repeat cached pass | Repeat vs stream |
| --- | --- | ---: | ---: | ---: | ---: |
| `ts` | — | 1,797,861 | 1,751,162 | 18,128,281 | 10.08× |
| `image` | `lookback` | 365,316 | 366,401 | 484,046 | 1.33× |
| `image` | `horizon` | 408,472 | 414,056 | 527,479 | 1.29× |
| `image` | `both` | 154,638 | 146,860 | 164,308 | 1.06× |
| `both` | `lookback` | 334,827 | 351,067 | 401,709 | 1.20× |
| `both` | `horizon` | 300,986 | 307,550 | 363,096 | 1.21× |
| `both` | `both` | 132,388 | 126,674 | 139,624 | 1.05× |

[Reusable buffer timings](cache.json). Callers must finish consuming a
batch or copy it before asking the iterator for another.

### Independent output arrays

| `output_type` | `image_window` | Stream | First cached pass | Repeat cached pass | Repeat vs stream |
| --- | --- | ---: | ---: | ---: | ---: |
| `ts` | — | 1,228,534 | 1,213,952 | 3,813,223 | 3.10× |
| `image` | `lookback` | 87,463 | 88,392 | 96,324 | 1.10× |
| `image` | `horizon` | 92,866 | 91,176 | 105,038 | 1.13× |
| `image` | `both` | 40,949 | 41,505 | 43,495 | 1.06× |
| `both` | `lookback` | 93,881 | 105,617 | 99,477 | 1.06× |
| `both` | `horizon` | 91,035 | 97,865 | 113,287 | 1.24× |
| `both` | `both` | 49,906 | 47,650 | 50,228 | 1.01× |

[Independent buffer timings](cache-fresh.json). This is the default storage
mode. The two tables were measured in separate runs. Use comparisons within
each row to judge the effect of caching.

## ETTm1 measurements

The non-OHLC file has 69,680 rows. The loader used all seven numeric series
as inputs, with 96 rows of history and a 96-row forecast of OT. The date
column was excluded. Each pass produced 69,489 pairs with buffer reuse.
The cache held 3,902,080 bytes. Past OT and future OT use the same stored
column.

| `output_type` | `image_window` | Stream | First cached pass | Repeat cached pass | Repeat vs stream |
| --- | --- | ---: | ---: | ---: | ---: |
| `ts` | — | 1,155,391 | 1,102,729 | 4,949,200 | 4.28× |

[ETTm1 timings](cache-ettm1.json).

## Method

The [benchmark](../../examples/benchmark_cache.py) compared all numeric
values, shapes, dtypes and pixels against the uncached Rust loader on both
the first and second cached passes. It then measured three independent
loaders over six rounds using each ordering once. Each rate is the sample
count divided by the median elapsed time of the six complete iterations.

- **Stream** opens, validates and parses the CSV each time.
- **First cached pass** starts with an empty cache each round. It parses
  the entire file before returning the first batch. Cache clearing occurs
  outside the timer.
- **Repeat cached pass** starts with rows already in Rust memory. The file
  metadata check, window extraction, output allocation or reuse, rendering
  and iteration are included as applicable.

The release build ran on Windows 11 with an Intel Core i7-1165G7, the
default Rayon pool, Python 3.12.3 and NumPy 2.4.6. File reads benefited
from a warm OS file cache. Measurements exclude loader construction,
split planning, model computation and device transfers. Raw times vary
with system load, especially for image output. For example, on some runs
the first cached pass was faster than the repeat pass. These results
measure whole-epoch throughput. First-batch latency is a separate cost.

## Reproduce

Run from the repository root with the release package installed and local
data in `sample_data/`.

```sh
python examples/benchmark_cache.py sample_data/BTCUSDT-1h.csv --json output/cache.json
python examples/benchmark_cache.py sample_data/BTCUSDT-1h.csv --fresh-buffers --json output/cache-fresh.json
python examples/benchmark_cache.py sample_data/ETTm1.csv --ts-target OT --horizon 96 --json output/cache-ettm1.json
```

See [cache usage and memory lifetime](../../README.md#cache-parsed-rows)
for details on splits, file changes and independent iterators.

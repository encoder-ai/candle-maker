# ETTm1 forecast validation

The local `sample_data/ETTm1.csv` contains 69,680 consecutive 15-minute
timestamps and seven finite numeric series in file order. These are HUFL,
HULL, MUFL, MULL, LUFL, LULL, and OT. The first timestamp is
2016-07-01 00:00 and the last is 2018-06-26 19:45. The input file stays
outside version control.

## Results

A 96-row lookback spans one day. With a 96-row horizon and stride 1, each
pass produced 69,489 complete pairs, including a final batch of 113. For
the 336-row horizon, the last batch contained 129 pairs. Links open the
individual pass durations, requested options, and resolved column names.

| Inputs → targets | Horizon | Pairs/pass | Python pairs/s | Rust pairs/s | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| [All seven → all seven](ettm1-all.json) | 96 | 69,489 | 231,588 | 1,176,668 | 5.08× |
| [All seven → OT](ettm1-ot.json) | 96 | 69,489 | 244,218 | 1,318,354 | 5.40× |
| [OT → OT](ettm1-single.json) | 96 | 69,489 | 499,874 | 2,035,043 | 4.07× |
| [Six inputs excluding OT → OT](ettm1-external.json) | 96 | 69,489 | 191,153 | 842,302 | 4.41× |
| [All seven → OT](ettm1-long.json) | 336 | 69,249 | 238,465 | 1,093,287 | 4.58× |

The six-input run also validates the ISO `date` column. The other timed
runs omit `time_column`, so the loader skips the date metadata. All cases
use reusable output, batch size 256, and contiguous float64 arrays.

## Checks and timing

- Before timing, compared every input and target array against a streaming
  [Python and NumPy reference](../../examples/_python_forecast.py). All five
  cases matched exactly.
- Separately loaded the numeric columns with `numpy.loadtxt`, checked all
  timestamps for 15-minute spacing, and enabled `time_column="date"` for
  all five cases. For every zero-based start `i`, the inputs matched
  `data[i:i+96]` and targets matched `data[i+96:i+96+horizon]` in their
  selected columns. Image mode rejected this file at the header.
- Timed six full passes per loader, alternating which ran first. Rates equal
  the pair count divided by median elapsed seconds. File opening, CSV reading,
  validation, windowing and output generation are included. The file cache
  was warm. Model execution and device transfers are excluded.
- Windows 11, Intel Core i7-1165G7, Python 3.12.3, NumPy 2.4.6, release
  extension. Input SHA-256
  `6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e`.

## Reproduce

After [building the release extension](../../README.md#develop-and-benchmark),
run the following command from the project root for the seven-input OT case.

```sh
python examples/benchmark_csv.py sample_data/ETTm1.csv --output-type ts --window-size 96 --horizon 96 --targets OT --reuse-buffer --compare-python --repeats 6
```

Keep the other flags and replace `--horizon 96 --targets OT` with the
options below to reproduce each configuration. Use `--json output.json`
to save the raw results.

| Report | Options |
| --- | --- |
| all | `--horizon 96` |
| ot | `--horizon 96 --targets OT` |
| single | `--horizon 96 --features OT` |
| external | `--horizon 96 --features HUFL HULL MUFL MULL LUFL LULL --targets OT --time-column date` |
| long | `--horizon 336 --targets OT` |

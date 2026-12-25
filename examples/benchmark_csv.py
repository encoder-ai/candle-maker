"""Time complete CSV passes, including parsing, windowing and RGB rendering."""

import argparse
import json
import platform
from itertools import zip_longest
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from candle_maker import CandleDataLoader


def batches(loader, raw):
    return loader.iter_ohlc() if raw else iter(loader)


def verify(loaders, raw):
    count = 0
    for i, (native, reference) in enumerate(zip_longest(
        batches(loaders["rust"], raw), batches(loaders["python"], raw)
    )):
        if (native is None or reference is None or native.dtype != reference.dtype
                or not np.array_equal(native, reference)):
            raise ValueError(f"batch {i} differs between loaders")
        count += len(native)
    print(f"Verified {count:,} identical samples before timing")
    return count


def measure(loader, raw):
    count = 0
    start = perf_counter()
    for batch in batches(loader, raw):
        count += len(batch)
        del batch
    return count, perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--candles", type=int, default=64)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--use-axis", action="store_true")
    parser.add_argument("--time-column")
    parser.add_argument("--reuse-buffer", action="store_true")
    parser.add_argument("--compare-python", action="store_true",
                        help="verify equality and alternate runs with the original Python loader")
    parser.add_argument("--ohlc-only", action="store_true", help="time raw windows without rendering")
    parser.add_argument("--json", type=Path, help="write settings and per-pass times")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    options = dict(
        window_size=args.candles, batch_size=args.batch_size, stride=args.stride,
        height=args.height, width=args.width, use_axis=args.use_axis, time_column=args.time_column,
        reuse_buffer=args.reuse_buffer,
    )
    loaders = {"rust": CandleDataLoader(args.csv, **options)}
    count = None
    if args.compare_python:
        from _python_csv import PythonCsvLoader
        loaders["python"] = PythonCsvLoader(args.csv, **options)
        count = verify(loaders, args.ohlc_only)
    elif next(batches(loaders["rust"], args.ohlc_only), None) is None:
        count = 0
    if count == 0:
        parser.error("CSV has fewer rows than one window")
    durations = {name: [] for name in loaders}
    for i in range(args.repeats):
        for name in (loaders if i % 2 == 0 else reversed(loaders)):
            current, elapsed = measure(loaders[name], args.ohlc_only)
            if count is not None and current != count:
                raise ValueError("CSV sample count changed during benchmark")
            count = current
            durations[name].append(elapsed)
    units = "windows" if args.ohlc_only else "images"
    print(f"{count:,} {units} per pass, batch size {args.batch_size}, {args.repeats} passes per loader")
    rates = {name: count / median(times) for name, times in durations.items()}
    for name, rate in rates.items():
        print(f"{name} median: {median(durations[name]):.4f} s, {rate:,.0f} {units}/s")
    if args.compare_python:
        print(f"Speedup: {rates['rust'] / rates['python']:.2f}x")
    if args.json:
        report = dict(csv=args.csv.name, options=options, ohlc_only=args.ohlc_only,
                      python=platform.python_version(), numpy=np.__version__, platform=platform.platform(),
                      count=count, verified=args.compare_python, seconds=durations, samples_per_second=rates)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

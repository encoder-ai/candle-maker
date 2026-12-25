"""Verify and time all seven supervised formats on a single OHLC CSV."""

import argparse
import json
import os
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from candle_maker import DataLoader, render, render_into
from _python_forecast import PythonForecastLoader


CONFIGS = [
    ("ts", None),
    ("image", "lookback"), ("image", "horizon"), ("image", "both"),
    ("both", "lookback"), ("both", "horizon"), ("both", "both"),
]


def reference(path, options, mode, window):
    """Stream dense OHLC pairs with Python CSV and NumPy, then render each chosen side."""
    loader = PythonForecastLoader(path, output_type="ts", **options)
    buffers = {}

    def convert(data, side):
        if window not in (side, "both"):
            return data
        if loader.reuse_buffer:
            if side not in buffers:
                buffers[side] = np.empty((len(data), loader.height, loader.width, 3), np.uint8)
            images = render_into(data, buffers[side][:len(data)])
        else:
            images = render(data, loader.height, loader.width)
        return (data, images) if mode == "both" else images

    for past, future in loader:
        yield convert(past, "lookback"), convert(future, "horizon")


def size(batch):
    x = batch[0]
    return len(x[0] if isinstance(x, tuple) else x)


def check(actual, expected):
    if isinstance(expected, tuple):
        if not isinstance(actual, tuple):
            raise ValueError("unexpected output structure")
        for a, b in zip(actual, expected, strict=True):
            check(a, b)
    elif not isinstance(actual, np.ndarray) or actual.dtype != expected.dtype or not np.array_equal(actual, expected):
        raise ValueError("mismatched output array")


def run(path, options, mode, window, repeats):
    native = DataLoader(path, output_type=mode, image_window=window, **options)
    loaders = {"rust": lambda: iter(native), "python": lambda: reference(path, options, mode, window)}
    count = 0
    for actual, expected in zip(native, loaders["python"](), strict=True):
        check(actual, expected)
        count += size(expected)
        del actual, expected
    if not count:
        raise ValueError("no complete samples")

    seconds = {name: [] for name in loaders}
    for repeat in range(repeats):
        for name in (loaders if repeat % 2 == 0 else reversed(loaders)):
            start = perf_counter()
            n = 0
            for batch in loaders[name]():
                n += size(batch)
                del batch
            seconds[name].append(perf_counter() - start)
            if n != count:
                raise ValueError("sample count changed")
    rates = {name: count / median(times) for name, times in seconds.items()}
    speedup = rates["rust"] / rates["python"]
    print(f"{mode:5} {window or '-':8} verified {count:,} pairs, "
          f"Rust {rates['rust']:,.0f}/s, Python {rates['python']:,.0f}/s, {speedup:.2f}x", flush=True)
    return dict(output_type=mode, image_window=window, verified_pairs=count,
                seconds=seconds, pairs_per_second=rates, speedup=speedup)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--window-size", type=int, default=96)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--reuse-buffer", action="store_true")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    options = dict(window_size=args.window_size, horizon=args.horizon, batch_size=args.batch_size,
                   stride=1, height=128, width=128, use_axis=False, reuse_buffer=args.reuse_buffer,
                   feature_columns=["open", "high", "low", "close"])
    results = [run(args.csv, options, mode, window, args.repeats) for mode, window in CONFIGS]
    if args.json:
        report = dict(csv=args.csv.name, options=options, repeats=args.repeats,
                      python=platform.python_version(), numpy=np.__version__, platform=platform.platform(),
                      logical_cpus=os.cpu_count(), rayon_threads=os.getenv("RAYON_NUM_THREADS"),
                      results=results)
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

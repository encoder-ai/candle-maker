"""Compare uncached, first cached and subsequent CSV passes for all forecast modes."""

import argparse
import json
import os
import platform
from dataclasses import replace
from itertools import permutations
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from benchmark_multimodal import CONFIGS, check, size
from candle_maker import DataLoader


def verify(stream, cached):
    count = 0
    for expected, actual in zip(stream, cached, strict=True):
        check(actual, expected)
        count += size(expected)
        del expected, actual
    if not count:
        raise ValueError("no complete samples")
    return count


def measure(loader, expected):
    n = 0
    start = perf_counter()
    for batch in loader:
        n += size(batch)
        del batch
    elapsed = perf_counter() - start
    if n != expected:
        raise ValueError("sample count changed")
    return elapsed


def run(stream, repeats):
    warm = replace(stream, cache=True)
    count = verify(stream, warm)
    if verify(stream, warm) != count:
        raise ValueError("cached sample count changed")
    loaders = dict(stream=stream, first=replace(stream, cache=True), warm=warm)
    times = {key: [] for key in loaders}
    orders = list(permutations(loaders))
    for i in range(repeats):
        for key in orders[i % len(orders)]:
            times[key].append(measure(loaders[key], count))
            if key == "first":
                loaders[key].clear_cache()
    rates = {key: count / median(ts) for key, ts in times.items()}
    speedup = rates["warm"] / rates["stream"]
    print(f"{stream.output_type:5} {stream.image_window or '-':8} verified {count:,} pairs, "
          f"stream {rates['stream']:,.0f}/s, first {rates['first']:,.0f}/s, "
          f"warm {rates['warm']:,.0f}/s, {speedup:.2f}x, {warm.cache_nbytes:,} bytes", flush=True)
    return dict(output_type=stream.output_type, image_window=stream.image_window, verified_pairs=count,
                cache_nbytes=warm.cache_nbytes, seconds=times, pairs_per_second=rates, speedup=speedup)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--ts-target", help="only benchmark numeric forecasts with this target")
    parser.add_argument("--fresh-buffers", action="store_true")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    options = dict(window_size=96, horizon=args.horizon, batch_size=256, stride=1,
                   height=128, width=128, use_axis=False, reuse_buffer=not args.fresh_buffers)
    if args.ts_target is None:
        configs = CONFIGS
        options["feature_columns"] = ["open", "high", "low", "close"]
    else:
        configs = [("ts", None)]
        options["target_columns"] = args.ts_target
    results = [run(DataLoader(args.csv, output_type=mode, image_window=window, **options), args.repeats)
               for mode, window in configs]
    if args.json:
        report = dict(csv=args.csv.name, options=options, repeats=args.repeats,
                      python=platform.python_version(), numpy=np.__version__, platform=platform.platform(),
                      logical_cpus=os.cpu_count(), rayon_threads=os.getenv("RAYON_NUM_THREADS"),
                      results=results)
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

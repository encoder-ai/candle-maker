"""Compare release packages and measure native stages on the same OHLC CSV."""
import argparse
import importlib.util
import json
import os
import platform
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

import candle_maker


def load_baseline(folder):
    spec = importlib.util.spec_from_file_location(
        "baseline_candle_maker", folder / "__init__.py", submodule_search_locations=[str(folder)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if Path(module._native.__file__).samefile(candle_maker._native.__file__):
        raise ValueError("use a separate baseline release package")
    return module


def arrays(batch):
    if isinstance(batch, tuple):
        for part in batch:
            yield from arrays(part)
    else:
        yield batch


def verify(loaders):
    count = 0
    for batches in zip(*loaders, strict=True):
        for group in zip(*(arrays(batch) for batch in batches), strict=True):
            if any(a.dtype != group[0].dtype or not np.array_equal(a, group[0]) for a in group[1:]):
                raise ValueError(f"mismatched output at sample {count}")
        count += len(next(arrays(batches[0])))
    if count == 0:
        raise ValueError("no complete samples")
    return count


def measure(loader):
    count = 0
    start = perf_counter()
    for batch in loader:
        x = batch[0] if isinstance(batch, tuple) else batch
        count += len(x[0] if isinstance(x, tuple) else x)
        del x, batch
    return count, perf_counter() - start


def stages(loader, expected):
    """Time the native calls separately from the public iterator benchmark."""
    stream = loader._stream()
    b = loader.batch_size
    numeric = loader.output_type in ("ts", "both")
    if numeric:
        features, targets = stream.forecast_columns()
        x = np.empty((b, loader.window_size, len(features)))
        y = np.empty((b, loader.horizon, len(targets)))
    sides = {"ts": (), "image": (False,), "both": (False, True)}[loader.output_type]
    images = [np.empty((b, loader.height, loader.width, 3), np.uint8) for _ in sides]
    elapsed = dict(advance=0., numeric=0., lookback=0., horizon=0.)
    count = 0
    while True:
        t = perf_counter()
        n = stream.advance()
        elapsed["advance"] += perf_counter() - t
        if not n:
            break
        count += n
        if numeric:
            t = perf_counter()
            stream.forecast_into(x[:n], y[:n])
            elapsed["numeric"] += perf_counter() - t
        for future, out in zip(sides, images, strict=True):
            t = perf_counter()
            stream.render_into(out[:n], loader.use_axis, future, len(sides) == 2)
            elapsed["horizon" if future else "lookback"] += perf_counter() - t
    if count != expected:
        raise ValueError("stage sample count changed")
    return elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--baseline-package", type=Path, help="unpacked candle_maker package directory")
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    modules = {"current": candle_maker}
    if args.baseline_package:
        modules["baseline"] = load_baseline(args.baseline_package.resolve())
    settings = dict(window_size=64, batch_size=256, height=128, width=128, stride=1,
                    reuse_buffer=True, use_axis=False)
    cases = {kind: dict(plot_type=kind) for kind in ("candle", "ohlc", "line", "hollow", "renko", "pnf")}
    cases.update(
        fresh=dict(reuse_buffer=False), axes=dict(use_axis=True),
        white=dict(background_color="white"), dark_rgb=dict(background_color="#1E1E2E"),
        small=dict(height=64, width=64), large=dict(height=256, width=256),
        batch64=dict(batch_size=64), batch512=dict(batch_size=512),
        ts=dict(output_type="ts", window_size=96, horizon=24),
        both=dict(output_type="both", image_window="both", window_size=96, horizon=24),
    )
    results = {}
    for name, changes in cases.items():
        options = settings | changes
        loaders = {key: m.DataLoader(args.csv, **options) for key, m in modules.items()}
        count = verify(loaders.values())
        times = {key: [] for key in loaders}
        for i in range(args.repeats):
            for key in (loaders if i % 2 == 0 else reversed(loaders)):
                n, seconds = measure(loaders[key])
                if n != count:
                    raise ValueError("sample count changed")
                times[key].append(seconds)
        rates = {key: count / median(ts) for key, ts in times.items()}
        result = dict(options=options, count=count, seconds=times, samples_per_second=rates)
        print(name, {k: round(v) for k, v in rates.items()}, flush=True)
        if name in ("candle", "small", "large", "axes", "ts", "both"):
            splits = [stages(loaders["current"], count) for _ in range(args.repeats)]
            result["stage_seconds"] = splits
            print("  ms", {k: round(1000 * median(s[k] for s in splits), 2) for k in splits[0]}, flush=True)
        results[name] = result
    if args.json:
        report = dict(csv=args.csv.name, repeats=args.repeats, python=platform.python_version(),
                      numpy=np.__version__, platform=platform.platform(), logical_cpus=os.cpu_count(),
                      rayon_threads=os.getenv("RAYON_NUM_THREADS"), results=results)
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

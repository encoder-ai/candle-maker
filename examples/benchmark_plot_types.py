"""Verify every chart against direct NumPy windows, then time full CSV passes."""
import argparse
import csv
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from candle_maker import DataLoader, render


PLOTS = ("candle", "line", "ohlc", "hollow", "renko", "pnf")
THEMES = {
    "default": {},
    "light": dict(background_color="white", up_color="#007F63", down_color="#C63443",
                  line_color="#195BBC", axis_color="#263D55"),
    "dark": dict(background_color="#1E1E2E", up_color="#55E5B5", down_color="#FF778B",
                 line_color="#87C8FF", axis_color="#D0D6E8"),
}


def read_reference(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        header = [s.strip().lower() for s in next(rows)]
        cols = [header.index(key) for key in ("open", "high", "low", "close")]
        return np.array([[float(row[i]) for i in cols] for row in rows if row], dtype=np.float64)


def verify(loader, windows, colors):
    count = 0
    for images in loader:
        expected = render(windows[count:count + len(images)], loader.height, loader.width,
                          plot_type=loader.plot_type, use_axis=loader.use_axis, **colors)
        if images.dtype != np.uint8 or not np.array_equal(images, expected):
            raise ValueError(f"{loader.plot_type} mismatch at batch starting at {count}")
        count += len(images)
    if count != len(windows):
        raise ValueError("unexpected chart count")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--window-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--colors", action="store_true", help="compare default, light and dark RGB themes")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    options = dict(window_size=args.window_size, batch_size=args.batch_size, height=args.height,
                   width=args.width, reuse_buffer=True, stride=1)
    data = read_reference(args.csv)
    windows = np.lib.stride_tricks.sliding_window_view(data, args.window_size, axis=0).transpose(0, 2, 1)
    themes = THEMES if args.colors else {"default": {}}
    cases = [(name, DataLoader(args.csv, plot_type=kind, use_axis=axis, **options, **colors))
             for kind in PLOTS for axis in (False, True) for name, colors in themes.items()]
    for name, loader in cases:
        verify(loader, windows, themes[name])
        print(f"Verified {len(windows):,} {name} {loader.plot_type} axis={loader.use_axis}", flush=True)

    timings = [[] for _ in cases]
    for i in range(args.repeats):
        # Rotate the starting configuration and alternate direction each round.
        order = np.roll(np.arange(len(cases)), i * 5)
        for j in (order if i % 2 == 0 else order[::-1]):
            _, loader = cases[j]
            start = perf_counter()
            count = sum(len(batch) for batch in loader)
            timings[j].append(perf_counter() - start)
            if count != len(windows):
                raise ValueError("chart count changed")
        print(f"Completed round {i + 1}", flush=True)

    results = []
    for (name, loader), times in zip(cases, timings, strict=True):
        rate = len(windows) / median(times)
        print(f"{name:7} {loader.plot_type:7} axis={str(loader.use_axis):5} {rate:,.0f} images/s")
        results.append(dict(theme=name, plot_type=loader.plot_type, use_axis=loader.use_axis, seconds=times,
                            images_per_second=rate))
    if args.json:
        report = dict(csv=args.csv.name, options=options, themes=themes, repeats=args.repeats,
                      rows=len(data), verified_images_per_config=len(windows),
                      python=platform.python_version(), numpy=np.__version__,
                      platform=platform.platform(), results=results)
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

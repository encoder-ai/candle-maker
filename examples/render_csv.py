"""Render consecutive CSV windows as PNG charts."""

import argparse
from pathlib import Path

from PIL import Image

from candle_maker import DataLoader

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=ROOT / "sample_data/BTCUSDT-1h.csv")
    parser.add_argument("--candles", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--stride", type=int, help="rows between starts (default: --candles)")
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--use-axis", action="store_true")
    parser.add_argument("--plot-type", choices=["candle", "line", "ohlc", "hollow", "renko", "pnf"],
                        default="candle")
    parser.add_argument("--axis-names", nargs=2, metavar=("X", "Y"))
    for role in ("background", "up", "down", "line", "axis"):
        parser.add_argument(f"--{role}-color", help="color name, #RGB or #RRGGBB")
    parser.add_argument("--line-columns", nargs="+")
    parser.add_argument("--brick-size", type=float)
    parser.add_argument("--box-size", type=float)
    parser.add_argument("--reversal", type=int, default=3)
    parser.add_argument("--time-column", help="ISO timestamp header for date/time axes")
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    args = parser.parse_args()
    stride = args.candles if args.stride is None else args.stride
    try:
        loader = DataLoader(
            args.csv, window_size=args.candles, batch_size=args.batch_size, stride=stride,
            height=args.height, width=args.width, use_axis=args.use_axis, time_column=args.time_column,
            drop_last=True, plot_type=args.plot_type, line_columns=args.line_columns,
            brick_size=args.brick_size, box_size=args.box_size, reversal=args.reversal,
            axis_names=tuple(args.axis_names) if args.axis_names else None,
            background_color=args.background_color, up_color=args.up_color, down_color=args.down_color,
            line_color=args.line_color, axis_color=args.axis_color,
        )
        images = next(iter(loader), None)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if images is None:
        parser.error(f"need {args.candles + (args.batch_size - 1) * stride} candles")
    args.output.mkdir(parents=True, exist_ok=True)
    for i, image in enumerate(images):
        path = args.output / f"chart_{i}.png"
        Image.fromarray(image).save(path)
        print(path)
    print(f"Rendered {images.shape}, dtype={images.dtype}")


if __name__ == "__main__":
    main()

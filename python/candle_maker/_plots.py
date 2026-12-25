"""Shared chart options for direct rendering and streaming."""
from math import isfinite
from numbers import Real
from operator import index
from typing import Literal

import numpy as np

PlotType = Literal["candle", "ohlc", "line", "hollow", "hollow_and_filled", "renko", "pnf"]
AxisNames = tuple[str, str]
RGB = tuple[int, int, int]
Color = str | RGB
LineColor = Color | tuple[Color, ...]
Colors = tuple[RGB | None, RGB | None, RGB | None, tuple[RGB, ...], RGB | None]
Chart = tuple[str, float | None, int, AxisNames | None, Colors | None]

_NAMED = {
    "black": (0, 0, 0), "white": (255, 255, 255),
    "red": (255, 0, 0), "green": (0, 255, 0), "blue": (0, 0, 255),
    "yellow": (255, 255, 0), "cyan": (0, 255, 255), "magenta": (255, 0, 255),
    "gray": (128, 128, 128), "grey": (128, 128, 128),
    "orange": (255, 165, 0), "purple": (128, 0, 128),
}


def _rgb(value: Color, name: str) -> RGB:
    if isinstance(value, str):
        key = value.strip().lower()
        if key in _NAMED:
            return _NAMED[key]
        if key.startswith("#") and len(key) in (4, 7) and all(c in "0123456789abcdef" for c in key[1:]):
            digits = key[1:] if len(key) == 7 else "".join(c * 2 for c in key[1:])
            r, g, b = bytes.fromhex(digits)
            return r, g, b
        raise ValueError(f"{name} must be a supported name, #RGB or #RRGGBB")
    if not isinstance(value, tuple):
        raise TypeError(f"{name} must be a color string or RGB tuple")
    if len(value) != 3:
        raise ValueError(f"{name} requires exactly three RGB channels")
    if any(isinstance(c, (bool, np.bool_)) or not isinstance(c, (int, np.integer)) for c in value):
        raise TypeError(f"{name} requires integer RGB channels")
    r, g, b = map(int, value)
    if not all(0 <= c <= 255 for c in (r, g, b)):
        raise ValueError(f"{name} channels must be between 0 and 255")
    return r, g, b


def color_spec(background_color, up_color, down_color, line_color, axis_color) -> Colors | None:
    if all(c is None for c in (background_color, up_color, down_color, line_color, axis_color)):
        return None
    lines = ()
    if line_color is not None:
        if isinstance(line_color, tuple) and line_color and isinstance(line_color[0], (tuple, str)):
            lines = tuple(_rgb(c, "line_color") for c in line_color)
        else:
            lines = (_rgb(line_color, "line_color"),)
    return (
        _rgb(background_color, "background_color") if background_color is not None else None,
        _rgb(up_color, "up_color") if up_color is not None else None,
        _rgb(down_color, "down_color") if down_color is not None else None,
        lines,
        _rgb(axis_color, "axis_color") if axis_color is not None else None,
    )


def chart_spec(plot_type, brick_size, box_size, reversal, axis_names, colors: Colors | None) -> Chart:
    if not isinstance(plot_type, str):
        raise TypeError("plot_type must be a string")
    if plot_type == "hollow_and_filled":
        plot_type = "hollow"
    if plot_type not in ("candle", "line", "ohlc", "hollow", "renko", "pnf"):
        raise ValueError("plot_type must be 'candle', 'line', 'ohlc', 'hollow', 'renko' or 'pnf'")
    for name, value, kind in (("brick_size", brick_size, "renko"), ("box_size", box_size, "pnf")):
        if value is not None:
            if plot_type != kind:
                raise ValueError(f"{name} requires plot_type='{kind}'")
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a number")
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
    if isinstance(reversal, (bool, np.bool_)):
        raise TypeError("reversal must be a positive integer")
    reversal = index(reversal)
    if reversal < 1:
        raise ValueError("reversal must be a positive integer")
    if reversal != 3 and plot_type != "pnf":
        raise ValueError("reversal requires plot_type='pnf'")
    if axis_names is not None:
        if not isinstance(axis_names, tuple) or len(axis_names) != 2:
            raise TypeError("axis_names must be an (x, y) tuple of strings")
        for label in axis_names:
            if not isinstance(label, str):
                raise TypeError("axis names must be strings")
            if not label.isascii() or not label.strip() or len(label) > 9 or not all(
                c.isalnum() or c in " .-" for c in label
            ):
                raise ValueError("axis names require 1-9 ASCII letters, digits, spaces, dots or hyphens")
        axis_names = tuple(label.upper() for label in axis_names)
    return plot_type, brick_size if brick_size is not None else box_size, reversal, axis_names, colors

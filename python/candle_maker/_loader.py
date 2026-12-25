"""Streaming or cached CSV input for image and time-series batches."""

from bisect import bisect_right
from collections.abc import Iterator, Sequence
from dataclasses import KW_ONLY, dataclass, field, replace
from fractions import Fraction
from math import isclose
from numbers import Real
from operator import index, itemgetter
from os import PathLike
from pathlib import Path
from threading import Lock
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import NDArray

from . import _native
from ._plots import AxisNames, Chart, Color, LineColor, PlotType, chart_spec, color_spec


_OHLC = ("open", "high", "low", "close")
_Numeric = NDArray[np.float64]
_Images = NDArray[np.uint8]
_Side = _Numeric | _Images | tuple[_Numeric, _Images]
_FileStamp = tuple[int, int, int, int]


class DataSplits(NamedTuple):
    """Chronological loaders, also unpackable as train, validation, test."""

    train: "DataLoader"
    validation: "DataLoader"
    test: "DataLoader"


@dataclass(frozen=True, slots=True)
class _Partition:
    rows: range
    offset: int
    line: int
    skip: int
    stamp: _FileStamp


def _stamp(path: Path) -> _FileStamp:
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


class _Cache:
    """Local to one immutable loader. Pickled workers start with an empty cache."""

    def __init__(self):
        self.lock = Lock()
        self.stamp: _FileStamp | None = None
        self.entries: dict[bool, _native.CsvStream] = {}

    def __reduce__(self):
        return type(self), ()


def _ratios(values: Sequence[float]) -> tuple[Fraction, ...]:
    if not isinstance(values, Sequence) or len(values) != 3:
        raise ValueError("ratios must contain train, validation and test fractions")
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) for v in values):
        raise TypeError("ratios must be real numbers")
    if not all(0 < v < 1 for v in values):
        raise ValueError("ratios must be positive and sum to 1")
    # Decimal inputs such as 0.7 should give exactly 63 out of 90 rows.
    parts = tuple(Fraction(str(v)) for v in values)
    total = sum(parts)
    if not isclose(total, 1.0, abs_tol=1e-7):
        raise ValueError("ratios must be positive and sum to 1")
    return tuple(part / total for part in parts)


def _names(value: Sequence[str], option: str) -> tuple[str, ...]:
    if isinstance(value, str):
        value = (value,)
    if not isinstance(value, Sequence) or not all(isinstance(s, str) for s in value):
        raise TypeError(f"{option} must be a column name or a sequence of names")
    names = tuple(s.strip() for s in value)
    if not names or not all(names) or len({s.lower() for s in names}) != len(names):
        raise ValueError(f"{option} must contain distinct, nonempty column names")
    return names


@dataclass(frozen=True, slots=True)
class DataLoader:
    """Stream images or supervised time-series batches from a UTF-8 CSV.

    output_type="image" (default) without a horizon yields uint8 OHLC images.
    With a horizon it replaces the indicated side(s) of (X, y) with images.
    output_type="both" pairs the numeric array with an image on those sides.
    image_window selects "lookback" (default), "horizon", or "both".
    plot_type selects candle, ohlc, hollow, line, renko or pnf. Line charts
    accept one or more numeric line_columns, including on non-OHLC files.
    With use_axis=True, axis_names can override the default (x, y) captions.
    Colors accept names, hex strings and RGB tuples. For multiple series
    line_color also accepts a tuple of colors in column order.
    output_type="ts" yields float64 (X, y) pairs of shape (B, window_size, features)
    and (B, horizon, targets). Targets immediately follow each lookback.
    Forecasts use OHLC when all four columns exist. Otherwise they use the
    non-time columns in CSV order. Targets default to the selected features.
    Call resolve_columns() to inspect the two selections before iteration.
    Use split() to partition source rows before building windows in any mode.
    With cache=True, the first pass parses the entire selected partition into
    Rust memory before yielding. Later passes reuse those rows until the file
    changes or clear_cache() is called. Outputs are always generated on demand.

    Each iteration starts at the first row of the loader. Window starts are
    separated by stride rows. Only complete windows are emitted. Set
    drop_last to omit a short final batch, or reuse_buffer to overwrite
    the same output arrays on each step. Use iter_ohlc() in image mode for raw windows.
    With use_axis=True, time_column labels time-based plots with ISO timestamps.
    """

    path: str | PathLike[str]
    _: KW_ONLY
    output_type: Literal["ts", "image", "both"] = "image"
    image_window: Literal["lookback", "horizon", "both"] | None = None
    plot_type: PlotType = "candle"
    line_columns: Sequence[str] | None = None
    brick_size: float | None = None
    box_size: float | None = None
    reversal: int = 3
    axis_names: AxisNames | None = None
    background_color: Color | None = None
    up_color: Color | None = None
    down_color: Color | None = None
    line_color: LineColor | None = None
    axis_color: Color | None = None
    window_size: int = 64
    horizon: int | None = None
    feature_columns: Sequence[str] | None = None
    target_columns: Sequence[str] | None = None
    batch_size: int = 256
    stride: int = 1
    height: int = 128
    width: int = 128
    use_axis: bool = False
    time_column: str | None = None
    drop_last: bool = False
    reuse_buffer: bool = False
    cache: bool = False
    _cache: _Cache | None = field(init=False, default=None, repr=False, compare=False)
    _partition: _Partition | None = field(default=None, repr=False)
    _chart: Chart = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "path", Path(self.path))
        if not isinstance(self.output_type, str):
            raise TypeError("output_type must be a string")
        mode = self.output_type
        if mode not in ("ts", "image", "both"):
            raise ValueError("output_type must be 'ts', 'image' or 'both'")
        colors = color_spec(self.background_color, self.up_color, self.down_color,
                            self.line_color, self.axis_color)
        if mode == "ts" and colors is not None:
            raise ValueError("chart colors require output_type='image' or 'both'")
        object.__setattr__(self, "_chart", chart_spec(
            self.plot_type, self.brick_size, self.box_size, self.reversal, self.axis_names, colors
        ))
        if mode == "ts" and (self.plot_type != "candle" or self.axis_names is not None):
            raise ValueError("plot_type and axis_names require image output")
        if self.line_columns is not None:
            if self.plot_type != "line":
                raise ValueError("line_columns requires plot_type='line'")
            object.__setattr__(self, "line_columns", _names(self.line_columns, "line_columns"))
        if self.image_window is not None:
            if not isinstance(self.image_window, str):
                raise TypeError("image_window must be a string")
            if self.image_window not in ("lookback", "horizon", "both"):
                raise ValueError("image_window must be 'lookback', 'horizon' or 'both'")
            if mode == "ts":
                raise ValueError("image_window requires output_type='image' or 'both'")
        if self.horizon is None and mode != "image":
            object.__setattr__(self, "horizon", 1)
        for name in ("window_size", "horizon", "batch_size", "stride", "height", "width"):
            value = getattr(self, name)
            if name == "horizon" and value is None:
                continue
            if isinstance(value, (bool, np.bool_)):
                raise TypeError(f"{name} must be a positive integer")
            value = index(value)
            if value < 1:
                raise ValueError(f"{name} must be a positive integer")
            object.__setattr__(self, name, value)
        for name in ("use_axis", "drop_last", "reuse_buffer", "cache"):
            value = getattr(self, name)
            if not isinstance(value, (bool, np.bool_)):
                raise TypeError(f"{name} must be a boolean")
            object.__setattr__(self, name, bool(value))
        if self.cache:
            object.__setattr__(self, "_cache", _Cache())
        if self.horizon is None and (self.image_window in ("horizon", "both")
                                     or self.feature_columns is not None or self.target_columns is not None):
            raise ValueError("forecast images and column selections require a horizon")
        if mode == "ts" and self.use_axis:
            raise ValueError("use_axis requires output_type='image' or 'both'")
        if self.use_axis and (self.height < 64 or self.width < 112):
            raise ValueError("use_axis=True requires height >= 64 and width >= 112")
        if self.time_column is not None:
            if not isinstance(self.time_column, str):
                raise TypeError("time_column must be a string")
            if not self.time_column.strip():
                raise ValueError("time_column must be nonempty")
        if self.horizon is not None:
            features = None if self.feature_columns is None else _names(self.feature_columns, "feature_columns")
            targets = features if self.target_columns is None else _names(self.target_columns, "target_columns")
            # Keep the existing OHLC/time conflict check before opening a file.
            # Rust resolves omitted columns when it reads the header.
            selected = (features or _OHLC) + (targets or ()) + (self.line_columns or ())
            if mode != "ts" and self.plot_type != "line":
                selected += _OHLC
            if self.time_column and self.time_column.strip().lower() in {s.lower() for s in selected}:
                raise ValueError("time_column cannot also be a numeric feature or target")
            object.__setattr__(self, "feature_columns", features)
            object.__setattr__(self, "target_columns", targets)

    def _open_stream(self, *, raw_ohlc: bool = False) -> _native.CsvStream:
        part = self._partition
        if part is not None and _stamp(self.path) != part.stamp:
            raise ValueError("CSV changed after splitting. Create new splits from the original loader.")
        forecast = None
        if self.horizon is not None:
            forecast = (self.horizon, self.feature_columns, self.target_columns)
        stream = _native.CsvStream(
            self.path, self.window_size, self.batch_size, self.stride,
            self.drop_last, self.time_column, forecast, self.output_type != "ts",
            None if raw_ohlc else self._chart, None if raw_ohlc else self.line_columns,
        )
        if part is not None:
            stream.select_rows(part.offset, part.line, part.skip, len(part.rows))
        return stream

    def _stream(self, *, raw_ohlc: bool = False) -> _native.CsvStream:
        cache = self._cache
        if cache is None:
            return self._open_stream(raw_ohlc=raw_ohlc)
        # Line plots may not contain the OHLC columns requested by iter_ohlc().
        raw = raw_ohlc and self.plot_type == "line"
        with cache.lock:
            stamp = _stamp(self.path)
            if stamp != cache.stamp:
                cache.entries.clear()
                cache.stamp = stamp
            if raw not in cache.entries:
                stream = self._open_stream(raw_ohlc=raw)
                stream.cache_rows()
                if _stamp(self.path) != stamp:
                    raise ValueError("CSV changed while caching. Retry on a stable file.")
                cache.entries[raw] = stream
            return cache.entries[raw].cached_iter()

    @property
    def cache_nbytes(self) -> int:
        """Bytes reserved for cached row arrays, excluding active output buffers."""
        cache = self._cache
        if cache is None:
            return 0
        with cache.lock:
            return sum(stream.cache_nbytes() for stream in cache.entries.values())

    def clear_cache(self) -> None:
        """Discard cached rows. Active iterators retain their own snapshot."""
        cache = self._cache
        if cache is not None:
            with cache.lock:
                cache.entries.clear()

    @property
    def row_range(self) -> range | None:
        """Zero-based source rows in this split, or None for an unsplit loader."""
        return self._partition.rows if self._partition is not None else None

    @property
    def sample_count(self) -> int | None:
        """Samples emitted per pass after drop_last, or None for an unsplit loader."""
        rows = self.row_range
        if rows is None:
            return None
        span = self.window_size + (self.horizon or 0)
        count = max(0, 1 + (len(rows) - span) // self.stride)
        return count - count % self.batch_size if self.drop_last else count

    def split(self, ratios: Sequence[float] = (0.7, 0.15, 0.15), *, gap: int = 0) -> DataSplits:
        """Divide raw CSV rows into disjoint train, validation and test loaders.

        Reserve gap unused rows at each boundary, then allocate the remaining
        rows by ratio, rounding train and validation down. Test gets the rest.
        Only whole windows (including every target) inside a split are emitted.
        Set time_column to enforce strictly increasing timestamps. Otherwise
        the CSV must already be in chronological order. Keep the CSV unchanged.
        """
        train, validation, _ = _ratios(ratios)
        if isinstance(gap, (bool, np.bool_)):
            raise TypeError("gap must be a nonnegative integer")
        gap = index(gap)
        if gap < 0:
            raise ValueError("gap must be a nonnegative integer")
        stamp = _stamp(self.path)
        total, checkpoints = self._open_stream().split_index()
        if stamp != _stamp(self.path):
            raise ValueError("CSV changed while splitting. Retry on a stable file.")
        available = total - 2 * gap
        if available < 0:
            raise ValueError("two gaps exceed the number of source rows")
        first = int(available * train)
        second = first + gap + int(available * validation)
        origin = 0 if self._partition is None else self._partition.rows.start

        def part(start: int, stop: int) -> DataLoader:
            i = bisect_right(checkpoints, start, key=itemgetter(0)) - 1
            row, offset, line = checkpoints[i]
            rows = range(origin + start, origin + stop)
            return replace(self, _partition=_Partition(rows, offset, line, start - row, stamp))

        return DataSplits(part(0, first), part(first + gap, second), part(second + gap, total))

    def resolve_columns(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Read the header and return (feature names, target names) in array order."""
        if self.horizon is None:
            raise ValueError("resolve_columns() requires a forecast, e.g. output_type='ts'")
        features, targets = self._open_stream().forecast_columns()
        return tuple(features), tuple(targets)

    def iter_ohlc(self, window: Literal["lookback", "horizon"] = "lookback") -> Iterator[_Numeric]:
        """Read independent OHLC windows aligned with the emitted samples."""
        if self.output_type == "ts":
            raise ValueError("iter_ohlc() requires output_type='image' or 'both'")
        if window not in ("lookback", "horizon") or (window == "horizon" and self.horizon is None):
            raise ValueError("choose 'lookback' or, for forecasts, 'horizon'")
        stream = self._stream(raw_ohlc=True)
        while stream.advance():
            yield stream.ohlc(window == "horizon")

    def _pairs(self, stream: _native.CsvStream) -> Iterator[tuple[_Side, _Side]]:
        assert self.horizon is not None
        features, targets = stream.forecast_columns()
        x_image = self.output_type != "ts" and self.image_window != "horizon"
        y_image = self.image_window in ("horizon", "both")
        x_numeric = self.output_type != "image" or not x_image
        y_numeric = self.output_type != "image" or not y_image
        x = y = None
        charts: dict[bool, _Images] = {}

        def side(values: _Numeric | None, draw: bool, future: bool, count: int) -> _Side:
            if not draw:
                assert values is not None
                return values
            if self.reuse_buffer:
                if future not in charts:
                    charts[future] = np.empty((count, self.height, self.width, 3), dtype=np.uint8)
                images = charts[future][:count]
                stream.render_into(images, self.use_axis, future, x_image and y_image)
            else:
                images = stream.render(self.height, self.width, self.use_axis, future)
            return images if values is None else (values, images)

        while count := stream.advance():
            if x_numeric and (x is None or not self.reuse_buffer):
                x = np.empty((count, self.window_size, len(features)), dtype=np.float64)
            if y_numeric and (y is None or not self.reuse_buffer):
                y = np.empty((count, self.horizon, len(targets)), dtype=np.float64)
            xb = x[:count] if x is not None else None
            yb = y[:count] if y is not None else None
            if xb is not None or yb is not None:
                stream.forecast_into(xb, yb)
            yield side(xb, x_image, False, count), side(yb, y_image, True, count)

    def __iter__(self) -> Iterator[_Images | tuple[_Side, _Side]]:
        stream = self._stream()
        if self.horizon is not None:
            yield from self._pairs(stream)
            return
        out = None
        while count := stream.advance():
            if self.reuse_buffer:
                if out is None:
                    out = np.empty((count, self.height, self.width, 3), dtype=np.uint8)
                batch = out[:count]
                stream.render_into(batch, self.use_axis)
                yield batch
            else:
                yield stream.render(self.height, self.width, self.use_axis)

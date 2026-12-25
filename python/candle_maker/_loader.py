"""Bounded-memory CSV input for image and time-series batches."""

from bisect import bisect_right
from collections.abc import Iterator, Sequence
from dataclasses import KW_ONLY, dataclass, field, replace
from fractions import Fraction
from math import isclose
from numbers import Real
from operator import index, itemgetter
from os import PathLike
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import NDArray

from . import _native


_OHLC = ("open", "high", "low", "close")
_SeriesBatch = tuple[NDArray[np.float64], NDArray[np.float64]]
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

    output_type="image" (default) yields (B, H, W, 3) uint8 OHLC images.
    output_type="ts" yields float64 (X, y) pairs of shape (B, window_size, features)
    and (B, horizon, targets). Targets immediately follow each lookback.
    Forecasts use OHLC when all four columns exist. Otherwise they use the
    non-time columns in CSV order. Targets default to the selected features.
    Call resolve_columns() to inspect the two selections before iteration.
    Use split() to partition source rows before building windows in either mode.

    Each iteration starts at the first row of the loader. Window starts are
    separated by stride rows. Only complete windows are emitted. Set
    drop_last to omit a short final batch, or reuse_buffer to overwrite
    the same output arrays on each step. Use iter_ohlc() in image mode for raw windows.
    With use_axis=True, time_column selects ISO timestamps instead of indices.
    """

    path: str | PathLike[str]
    _: KW_ONLY
    output_type: Literal["ts", "image"] = "image"
    window_size: int = 64
    horizon: int = 1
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
    _partition: _Partition | None = field(default=None, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "path", Path(self.path))
        if not isinstance(self.output_type, str):
            raise TypeError("output_type must be a string")
        mode = self.output_type
        if mode not in ("ts", "image"):
            raise ValueError("output_type must be 'ts' or 'image'")
        for name in ("window_size", "horizon", "batch_size", "stride", "height", "width"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)):
                raise TypeError(f"{name} must be a positive integer")
            value = index(value)
            if value < 1:
                raise ValueError(f"{name} must be a positive integer")
            object.__setattr__(self, name, value)
        for name in ("use_axis", "drop_last", "reuse_buffer"):
            value = getattr(self, name)
            if not isinstance(value, (bool, np.bool_)):
                raise TypeError(f"{name} must be a boolean")
            object.__setattr__(self, name, bool(value))
        if mode == "image" and (self.horizon != 1 or self.feature_columns is not None
                                   or self.target_columns is not None):
            raise ValueError("horizon, feature_columns and target_columns require output_type='ts'")
        if mode == "ts" and self.use_axis:
            raise ValueError("use_axis requires output_type='image'")
        if self.use_axis and (self.height < 64 or self.width < 112):
            raise ValueError("use_axis=True requires height >= 64 and width >= 112")
        if self.time_column is not None:
            if not isinstance(self.time_column, str):
                raise TypeError("time_column must be a string")
            if not self.time_column.strip():
                raise ValueError("time_column must be nonempty")
        if mode == "ts":
            features = None if self.feature_columns is None else _names(self.feature_columns, "feature_columns")
            targets = features if self.target_columns is None else _names(self.target_columns, "target_columns")
            # Keep the existing OHLC/time conflict check before opening a file.
            # Rust resolves omitted columns when it reads the header.
            selected = (features or _OHLC) + (targets or ())
            if self.time_column and self.time_column.strip().lower() in {s.lower() for s in selected}:
                raise ValueError("time_column cannot also be a numeric feature or target")
            object.__setattr__(self, "feature_columns", features)
            object.__setattr__(self, "target_columns", targets)

    def _stream(self) -> _native.CsvStream:
        part = self._partition
        if part is not None and _stamp(self.path) != part.stamp:
            raise ValueError("CSV changed after splitting. Create new splits from the original loader.")
        forecast = None
        if self.output_type == "ts":
            forecast = (self.horizon, self.feature_columns, self.target_columns)
        stream = _native.CsvStream(
            self.path, self.window_size, self.batch_size, self.stride,
            self.drop_last, self.time_column, forecast,
        )
        if part is not None:
            stream.select_rows(part.offset, part.line, part.skip, len(part.rows))
        return stream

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
        span = self.window_size + (self.horizon if self.output_type == "ts" else 0)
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
        total, checkpoints = self._stream().split_index()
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
        if self.output_type != "ts":
            raise ValueError("resolve_columns() requires output_type='ts'")
        features, targets = self._stream().forecast_columns()
        return tuple(features), tuple(targets)

    def iter_ohlc(self) -> Iterator[NDArray[np.float64]]:
        """Read independent, contiguous (B, window_size, 4) float64 batches."""
        if self.output_type != "image":
            raise ValueError("iter_ohlc() requires output_type='image'")
        stream = self._stream()
        while stream.advance():
            yield stream.ohlc()

    def _pairs(self, stream: _native.CsvStream) -> Iterator[_SeriesBatch]:
        features, targets = stream.forecast_columns()
        buffers = None
        while count := stream.advance():
            if buffers is None or not self.reuse_buffer:
                buffers = (
                    np.empty((count, self.window_size, len(features)), dtype=np.float64),
                    np.empty((count, self.horizon, len(targets)), dtype=np.float64),
                )
            x, y = buffers
            batch = x[:count], y[:count]
            stream.forecast_into(*batch)
            yield batch

    def __iter__(self) -> Iterator[NDArray[np.uint8] | _SeriesBatch]:
        stream = self._stream()
        if self.output_type == "ts":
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

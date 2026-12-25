"""Bounded-memory CSV input for the native batch renderer."""

from collections.abc import Iterator
from dataclasses import KW_ONLY, dataclass
from operator import index
from os import PathLike
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from . import _native


@dataclass(frozen=True, slots=True)
class CandleDataLoader:
    """Stream batches of (B, H, W, 3) uint8 images from a UTF-8 OHLC CSV.

    Each iteration opens the file from the beginning. Window starts are
    separated by stride rows. Only complete windows are emitted. Set
    drop_last to omit a short final batch, or reuse_buffer to overwrite
    the same RGB storage on each step. Use iter_ohlc() for raw windows.
    With use_axis=True, time_column selects ISO timestamps instead of indices.
    """

    path: str | PathLike[str]
    _: KW_ONLY
    window_size: int = 64
    batch_size: int = 256
    stride: int = 1
    height: int = 128
    width: int = 128
    use_axis: bool = False
    time_column: str | None = None
    drop_last: bool = False
    reuse_buffer: bool = False

    def __post_init__(self):
        object.__setattr__(self, "path", Path(self.path))
        for name in ("window_size", "batch_size", "stride", "height", "width"):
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
        if self.use_axis and (self.height < 64 or self.width < 112):
            raise ValueError("use_axis=True requires height >= 64 and width >= 112")
        if self.time_column is not None:
            if not isinstance(self.time_column, str):
                raise TypeError("time_column must be a string")
            if not self.time_column.strip():
                raise ValueError("time_column must be nonempty")

    def _stream(self) -> _native.CsvStream:
        return _native.CsvStream(
            self.path, self.window_size, self.batch_size, self.stride,
            self.drop_last, self.time_column,
        )

    def iter_ohlc(self) -> Iterator[NDArray[np.float64]]:
        """Read independent, contiguous (B, window_size, 4) float64 batches."""
        stream = self._stream()
        while stream.advance():
            yield stream.ohlc()

    def __iter__(self) -> Iterator[NDArray[np.uint8]]:
        stream = self._stream()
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

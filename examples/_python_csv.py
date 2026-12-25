"""Frozen Python CSV loop for benchmark comparison only."""

import csv
from datetime import datetime
from math import isfinite

import numpy as np

from candle_maker import CandleDataLoader, _native
from candle_maker._timestamps import normalize_time, time_ticks


def _column(header: list[str], name: str) -> int:
    key = name.strip().casefold()
    if header.count(key) != 1:
        raise ValueError(f"CSV header must contain exactly one {name!r} column")
    return header.index(key)


def _rows(path, time_column):
    with open(path, newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream, strict=True)
        awareness = None
        timestamp = None
        try:
            fields = next((row for row in reader if row), [])
            header = [key.strip().casefold() for key in fields]
            op_col, high_col, low_col, close_col = (
                _column(header, key) for key in ("open", "high", "low", "close")
            )
            time_col = _column(header, time_column) if time_column is not None else None
            for row in reader:
                if not row:
                    continue
                if len(row) != len(header):
                    raise ValueError(f"expected {len(header)} fields, found {len(row)}")
                op, high = float(row[op_col]), float(row[high_col])
                low, close = float(row[low_col]), float(row[close_col])
                if not (isfinite(low) and isfinite(high) and low <= op <= high and low <= close <= high):
                    raise ValueError("invalid OHLC: expected finite prices and low <= open/close <= high")
                if time_col is not None:
                    raw = row[time_col].strip()
                    # Python 3.10's fromisoformat does not accept a terminal Z.
                    value = datetime.fromisoformat(raw[:-1] + "+00:00" if raw.endswith("Z") else raw)
                    timestamp, awareness = normalize_time(value, awareness, time_column)
                yield (op, high, low, close), timestamp
        except (csv.Error, ValueError) as error:
            raise ValueError(f"{path}, line {reader.line_num}: {error}") from error


def _windows(prices, size, step):
    data = np.asarray(prices, dtype=np.float64)
    if size == step:
        return data[:len(data) // size * size].reshape(-1, size, 4)
    views = np.lib.stride_tricks.sliding_window_view(data, size, axis=0)
    return views[::step].transpose(0, 2, 1).copy(order="C")


class PythonCsvLoader(CandleDataLoader):

    def _batches(self):
        size = self.window_size
        # For strides larger than a window, omit gap rows from storage.
        step = min(self.stride, size)
        needed = size + (self.batch_size - 1) * step
        prices = []
        times = []
        for i, (row, timestamp) in enumerate(_rows(self.path, self.time_column)):
            if self.stride > size and i % self.stride >= size:
                continue
            prices.append(row)
            if timestamp is not None and self.use_axis:
                times.append(timestamp)
            if len(prices) == needed:
                yield _windows(prices, size, step), times
                # Carry exactly the overlap into the next batch.
                del prices[:self.batch_size * step]
                del times[:self.batch_size * step]

        if not self.drop_last and len(prices) >= size:
            yield _windows(prices, size, step), times

    def iter_ohlc(self):
        """Read independent, contiguous (B, window_size, 4) float64 batches."""
        for data, _ in self._batches():
            yield data

    def __iter__(self):
        out = None
        step = min(self.stride, self.window_size)
        for data, times in self._batches():
            ticks = None
            if times:
                samples = (times[i:i + self.window_size] for i in range(0, len(data) * step, step))
                ticks = time_ticks(samples, self.width)
            if self.reuse_buffer:
                if out is None:
                    out = np.empty((len(data), self.height, self.width, 3), dtype=np.uint8)
                batch = out[:len(data)]
                _native.render_into(data, batch, self.use_axis, ticks)
                yield batch
            else:
                yield _native.render(data, self.height, self.width, self.use_axis, ticks)

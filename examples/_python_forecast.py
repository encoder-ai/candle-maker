"""Streaming csv.reader + NumPy reference for forecast benchmarks."""

import csv
from datetime import datetime
from itertools import islice
from operator import itemgetter

import numpy as np

from candle_maker import DataLoader
from candle_maker._timestamps import normalize_time
from _python_csv import _column


class PythonForecastLoader(DataLoader):
    def __iter__(self):
        size = self.window_size + self.horizon
        step = min(size, self.stride)
        needed = size + (self.batch_size - 1) * step
        with self.path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            fields = next((row for row in reader if row), [])
            header = [s.strip().casefold() for s in fields]
            time = _column(header, self.time_column) if self.time_column else None
            names = self.feature_columns
            if names is None:
                ohlc = ("open", "high", "low", "close")
                if all(name in header for name in ohlc):
                    names = ohlc
                elif time is not None:
                    names = [name for i, name in enumerate(header) if i != time]
                else:
                    names = [name for name in header if name not in ("date", "datetime", "time", "timestamp")]
            if not names or not all(names):
                raise ValueError("forecast requires nonempty numeric columns")
            features = [_column(header, name) for name in names]
            targets = [_column(header, name) for name in (self.target_columns or names)]
            selected = list(dict.fromkeys(features + targets))
            select = itemgetter(*selected)
            target_indices = [selected.index(i) for i in targets]

            def records():
                awareness = None
                for i, row in enumerate(filter(bool, reader)):
                    if len(row) != len(header):
                        raise ValueError(f"field count mismatch on line {reader.line_num}")
                    if time is not None:
                        raw = row[time].strip()
                        date = datetime.fromisoformat(raw[:-1] + "+00:00" if raw.endswith("Z") else raw)
                        _, awareness = normalize_time(date, awareness, self.time_column)
                    values = select(row)
                    if self.stride > size and i % self.stride >= size:
                        if not np.isfinite(np.asarray(values, dtype=np.float64)).all():
                            raise ValueError("nonfinite data")
                        continue
                    yield values

            rows = records()
            carry = np.empty((0, len(selected)), dtype=np.float64)
            buffers = None
            while True:
                block = np.asarray(list(islice(rows, needed - len(carry))), dtype=np.float64)
                block = block.reshape(-1, len(selected))
                if not np.isfinite(block).all():
                    raise ValueError("nonfinite data")
                if len(carry):
                    block = np.concatenate((carry, block))
                if len(block) < size or (self.drop_last and len(block) < needed):
                    return
                windows = np.lib.stride_tricks.sliding_window_view(block, size, axis=0)
                windows = windows[::step].transpose(0, 2, 1)
                n = len(windows)
                if buffers is None or not self.reuse_buffer:
                    buffers = (np.empty((n, self.window_size, len(features))),
                               np.empty((n, self.horizon, len(targets))))
                x, y = buffers[0][:n], buffers[1][:n]
                x[:] = windows[:, :self.window_size, :len(features)]
                future = windows[:, self.window_size:]
                if target_indices == list(range(len(selected))):
                    y[:] = future
                else:
                    for col, index in enumerate(target_indices):
                        y[:, :, col] = future[:, :, index]
                yield x, y
                if len(block) < needed:
                    return
                carry = block[n * step:]

from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np
import pytest

from candle_maker import DataLoader, DataSplits, render


def prices_file(path, count, *, change_after=None):
    """The open price encodes the zero-based source row."""
    records = []
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        stream.write("time,open,high,low,close,note\r\n")
        for i in range(count):
            if i % 11 == 0:
                stream.write("\r\n")
            value = i if change_after is None or i < change_after else 2 * i + 100
            close = value + (1 if value % 3 else -1)
            time = datetime(2020, 1, 1) + timedelta(minutes=i)
            records.append(dict(time=time, open=value, high=value + 2, low=value - 2, close=close))
            stream.write(f'{time},{value},{value + 2},{value - 2},{close},"a,\r\nb"\r\n')
    return records


@pytest.mark.parametrize("stride", [1, 3, 7, 11])
@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("drop", [False, True])
def test_forecast_splits_are_disjoint_including_horizons(tmp_path, stride, reuse, drop):
    path = tmp_path / "prices.csv"
    prices_file(path, 155)
    loader = DataLoader(path, output_type="ts", window_size=4, horizon=3, stride=stride,
                        batch_size=4, reuse_buffer=reuse, drop_last=drop,
                        time_column="time", feature_columns="open")
    splits = loader.split((0.5, 0.3, 0.2), gap=2)
    assert isinstance(splits, DataSplits)
    assert splits == (splits.train, splits.validation, splits.test)
    assert loader.row_range is None and loader.sample_count is None
    used = set()
    for part, rows in zip(splits, [range(75), range(77, 122), range(124, 155)], strict=True):
        assert part.row_range == rows
        starts = np.arange(rows.start, rows.stop - 6, stride)
        if drop:
            starts = starts[:len(starts) // 4 * 4]
        assert part.sample_count == len(starts)
        seen = set()
        offset = 0
        for x, y in part:
            n = len(x)
            assert n == min(4, len(starts) - offset)
            expected = starts[offset:offset + n, None] + np.arange(7)
            np.testing.assert_array_equal(x[:, :, 0], expected[:, :4])
            np.testing.assert_array_equal(y[:, :, 0], expected[:, 4:])
            seen.update(x.flat)
            seen.update(y.flat)
            offset += n
        assert offset == len(starts)
        assert seen.issubset(rows) and seen.isdisjoint(used)
        used.update(seen)
        assert sum(len(x) for x, _ in part) == len(starts)


@pytest.mark.parametrize("stride", [1, 3, 8])
@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("dated", [False, True])
def test_image_and_raw_splits_match_standalone_render(tmp_path, stride, reuse, dated):
    path = tmp_path / "prices.csv"
    records = prices_file(path, 90)
    loader = DataLoader(path, window_size=5, batch_size=4, height=64, width=160,
                        use_axis=dated, time_column="time" if dated else None,
                        reuse_buffer=reuse, stride=stride)
    for part, rows in zip(loader.split(), [range(63), range(63, 76), range(76, 90)], strict=True):
        assert part.row_range == rows
        starts = range(rows.start, rows.stop - 4, stride)
        expected = [records[i:i + 5] for i in starts]
        assert part.sample_count == len(expected)
        raw = np.concatenate(list(part.iter_ohlc()))
        np.testing.assert_array_equal(raw[:, :, 0], np.array(starts)[:, None] + np.arange(5))
        images = np.concatenate([batch.copy() for batch in part])
        np.testing.assert_array_equal(images, render(expected, 64, 160, use_axis=dated))


def test_multivariate_splits_keep_input_and_target_channels(tmp_path):
    path = tmp_path / "measurements.csv"
    path.write_text("date,power,temp\n" + "".join(
        f"2024-01-{i + 1:02},{i},{100 + i}\n" for i in range(30)
    ))
    loader = DataLoader(path, output_type="ts", time_column="date", target_columns="temp",
                        window_size=2, horizon=2)
    for part, start, stop in zip(loader.split(), [0, 21, 25], [21, 25, 30], strict=True):
        assert part.resolve_columns() == (("power", "temp"), ("temp",))
        (x, y), = part
        rows = np.arange(start, stop - 3)[:, None] + np.arange(2)
        np.testing.assert_array_equal(x, np.stack([rows, rows + 100], axis=-1))
        np.testing.assert_array_equal(y, (rows + 102)[..., None])


def test_image_gaps_and_drop_last_are_local_to_each_split(tmp_path):
    path = tmp_path / "prices.csv"
    prices_file(path, 104)
    charts = DataLoader(path, window_size=5, batch_size=4, drop_last=True, stride=2)
    parts = charts.split((0.6, 0.3, 0.1), gap=2)
    for part, start, count in zip(parts, [0, 62, 94], [28, 12, 0], strict=True):
        assert part.sample_count == count
        assert [len(batch) for batch in part] == [4] * (count // 4)
        opens = [row[0, 0] for batch in part.iter_ohlc() for row in batch]
        assert opens == list(range(start, start + 2 * count, 2))


def test_short_partitions_never_borrow_rows(tmp_path):
    path = tmp_path / "tiny.csv"
    prices_file(path, 10)
    loader = DataLoader(path, output_type="ts", window_size=3, horizon=2)
    parts = loader.split((.5, .3, .2))
    assert [p.sample_count for p in parts] == [1, 0, 0]
    assert list(parts.validation) == list(parts.test) == []
    assert [len(x) for x, _ in loader] == [6]
    assert list(replace(parts.train, drop_last=True)) == []
    assert all(list(p) == [] for p in loader.split(gap=5))
    with pytest.raises(ValueError, match="gaps"):
        loader.split(gap=6)
    prices_file(path, 0)
    assert all(p.sample_count == 0 and list(p) == [] for p in loader.split())


@pytest.mark.parametrize("mode", ["ts", "image"])
def test_changing_future_values_cannot_change_training_outputs(tmp_path, mode):
    path = tmp_path / "series.csv"
    prices_file(path, 100)
    other = tmp_path / "changed.csv"
    prices_file(other, 100, change_after=70)
    loader = DataLoader(path, output_type=mode, window_size=5, height=20, width=32)
    a, b = loader.split(), replace(loader, path=other).split()
    for first, second in zip(a.train, b.train, strict=True):
        if mode == "ts":
            for x, y in zip(first, second, strict=True):
                np.testing.assert_array_equal(x, y)
        else:
            np.testing.assert_array_equal(first, second)
    assert not np.array_equal(next(iter(a.test))[0], next(iter(b.test))[0])


def test_index_counts_csv_records_and_keeps_absolute_line_numbers(tmp_path):
    path = tmp_path / "large.csv"
    prices_file(path, 10000)
    loader = DataLoader(path, output_type="ts", window_size=3, horizon=2,
                        time_column="time", feature_columns="open", batch_size=128)
    train, validation, test = loader.split()
    assert [p.row_range.start for p in (train, validation, test)] == [0, 7000, 8500]
    for part in (test, validation, train):
        actual = np.concatenate([x[:, 0, 0] for x, _ in part])
        np.testing.assert_array_equal(actual, np.arange(part.row_range.start, part.row_range.stop - 4))
    # Nested partitions keep absolute coordinates and never escape their parent.
    sub = test.split((.6, .2, .2), gap=5)
    assert sub.train.row_range == range(8500, 9394)
    assert sub.test.row_range == range(9702, 10000)
    assert next(iter(sub.test))[0][0, 0, 0] == 9702
    with path.open("a", encoding="utf-8") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="changed"):
        next(iter(train))


def test_numeric_errors_are_local_to_the_selected_split(tmp_path):
    path = tmp_path / "large.csv"
    path.write_bytes(b"v\r\n" + b"1\r\n" * 8999 + b"oops\r\n" + b"2\r\n" * 1000)
    train, validation, test = DataLoader(path, output_type="ts", window_size=1).split()
    assert sum(len(x) for x, _ in train) == 6999
    assert sum(len(x) for x, _ in validation) == 1499
    with pytest.raises(ValueError, match="line 9001: invalid number"):
        list(test)


@pytest.mark.parametrize("mode", ["ts", "image"])
@pytest.mark.parametrize("last", ["2024-01-01T10:00Z", "2024-01-01T12:00+02:00", "2024-01-01T09:00Z"])
def test_explicit_clock_rejects_reversals_and_duplicate_instants(tmp_path, mode, last):
    path = tmp_path / "clock.csv"
    path.write_text(f"time,open,high,low,close\n2024-01-01T10:00Z,1,2,0,1\n{last},1,2,0,1\n")
    loader = DataLoader(path, output_type=mode, window_size=1, time_column="time")
    assert len(list(loader)) == 1  # Unsplit iteration continues to preserve input order.
    with pytest.raises(ValueError, match="line 3: .*strictly increasing"):
        loader.split()


def test_independent_reused_buffers_and_epochs(tmp_path):
    path = tmp_path / "prices.csv"
    prices_file(path, 100)
    loader = DataLoader(path, output_type="ts", window_size=4, reuse_buffer=True, batch_size=3)
    train, val, test = loader.split()
    train_iter = iter(train)
    x, y = next(train_iter)
    x2, y2 = next(iter(val))
    assert not np.shares_memory(x, x2) and not np.shares_memory(y, y2)
    next(train_iter)
    assert x[0, 0, 0] == 3 and x2[0, 0, 0] == 70
    assert next(iter(test))[0][0, 0, 0] == 85
    assert next(iter(train))[0][0, 0, 0] == 0


@pytest.mark.parametrize("ratios", [(0.8, 0.2), (0.7, 0.2, 0.2), (1, 0, 0),
                                   (-1, 1, 1), (float("nan"), .1, .1), (float("inf"), .1, .1)])
def test_bad_ratios_fail_before_io(ratios):
    with pytest.raises(ValueError, match="ratios"):
        DataLoader("missing.csv").split(ratios)


@pytest.mark.parametrize("gap", [-1, True, 1.5])
def test_bad_gap_fails_before_io(gap):
    with pytest.raises((TypeError, ValueError)):
        DataLoader("missing.csv").split(gap=gap)


def test_ratios_reject_boolean_and_string(tmp_path):
    for value in [False, "0.7"]:
        with pytest.raises(TypeError, match="ratios"):
            DataLoader(tmp_path / "absent").split((value, .15, .15))

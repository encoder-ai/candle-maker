"""Cache behavior, validation and parity with bounded streaming."""

import os
import pickle
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np
import pytest

from candle_maker import DataLoader


@pytest.fixture
def prices(tmp_path):
    path = tmp_path / "prices.csv"
    start = datetime(2024, 1, 1)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        stream.write("time,open,high,low,close,volume,note\r\n")
        for i in range(71):
            time = start + timedelta(hours=i)
            stream.write(f'{time},{i},{i + 2},{i - 1},{i + 1},{100 - i},"a,\nb"\r\n')
    return path


def same(actual, expected):
    if isinstance(expected, tuple):
        assert isinstance(actual, tuple)
        for a, b in zip(actual, expected, strict=True):
            same(a, b)
    else:
        assert actual.dtype == expected.dtype
        assert actual.flags.c_contiguous
        np.testing.assert_array_equal(actual, expected)


def compare(cached, stream):
    for actual, expected in zip(cached, stream, strict=True):
        same(actual, expected)


@pytest.mark.parametrize("mode,side", [
    ("ts", None),
    ("image", "lookback"), ("image", "horizon"), ("image", "both"),
    ("both", "lookback"), ("both", "horizon"), ("both", "both"),
])
@pytest.mark.parametrize("stride,drop", [(1, False), (3, True), (7, False), (11, False)])
@pytest.mark.parametrize("reuse", [False, True])
def test_forecast_epochs(prices, mode, side, stride, drop, reuse):
    stream = DataLoader(prices, output_type=mode, image_window=side, window_size=5,
                        horizon=2, stride=stride, batch_size=4, drop_last=drop,
                        feature_columns=["volume", "low"], target_columns=["open", "low"],
                        reuse_buffer=reuse, time_column="time", use_axis=mode != "ts",
                        height=64, width=128)
    cached = replace(stream, cache=True)
    assert cached.cache_nbytes == 0
    compare(cached, stream)
    assert cached.cache_nbytes > 0
    compare(cached, stream)
    assert stream.cache_nbytes == 0


@pytest.mark.parametrize("kind", ["candle", "ohlc", "line", "hollow", "renko", "pnf"])
def test_image_epochs_and_raw_ohlc(prices, kind):
    stream = DataLoader(prices, plot_type=kind, window_size=13, batch_size=5, stride=2,
                        line_columns=["close", "volume"] if kind == "line" else None,
                        background_color="#1E1E2E", use_axis=True, time_column="time")
    cached = replace(stream, cache=True)
    compare(cached, stream)
    before = cached.cache_nbytes
    for _ in range(2):
        compare(cached.iter_ohlc(), stream.iter_ohlc())
        compare(cached, stream)
    assert (cached.cache_nbytes > before) == (kind == "line")
    cached.clear_cache()
    assert cached.cache_nbytes == 0


def test_lazy_shared_rows_and_independent_iterators(prices, monkeypatch):
    loader = DataLoader(prices, output_type="ts", window_size=4, horizon=3,
                        feature_columns="open", batch_size=2, cache=True, reuse_buffer=True)
    assert loader.resolve_columns() == (("open",), ("open",))
    assert loader.cache_nbytes == 0
    a = iter(loader)
    x, y = next(a)
    x.fill(-99)
    y.fill(-99)
    assert loader.cache_nbytes == 71 * 8

    def unexpected_open(*args, **kwargs):
        pytest.fail("warm pass reopened the CSV")

    monkeypatch.setattr(DataLoader, "_open_stream", unexpected_open)
    b = iter(loader)
    u, v = next(b)
    assert not np.shares_memory(x, u)
    assert (u[0, 0, 0], v[0, 0, 0]) == (0, 4)
    assert next(a)[0][0, 0, 0] == 2
    assert u[0, 0, 0] == 0
    loader.clear_cache()
    assert loader.cache_nbytes == 0
    assert next(b)[0][0, 0, 0] == 2
    assert next(a)[0][0, 0, 0] == 4


def test_partition_cache_isolation_and_gaps(prices):
    parent = DataLoader(prices, output_type="ts", window_size=3, horizon=2,
                        feature_columns="open", batch_size=3, cache=True)
    next(iter(parent))
    parts = parent.split(gap=2)
    assert all(p.cache_nbytes == 0 for p in parts)
    for i, part in enumerate(parts):
        for _ in range(2):
            windows = np.concatenate([np.concatenate((x, y), axis=1) for x, y in part])
            assert len(windows) == part.sample_count
            expected = part.row_range.start + np.arange(part.sample_count)[:, None] + np.arange(5)
            np.testing.assert_array_equal(windows[:, :, 0], expected)
        assert part.cache_nbytes == len(part.row_range) * 8
        assert all(p.cache_nbytes == 0 for p in parts[i + 1:])
    assert parent.cache_nbytes == 71 * 8
    child = parts.train.split().train
    assert child.cache_nbytes == 0
    compare(child, replace(child, cache=False))


def test_split_cache_never_parses_held_out_values(tmp_path):
    path = tmp_path / "rows.csv"
    path.write_text("x\n" + "".join(f"{i}\n" for i in range(99)) + "bad\n")
    loader = DataLoader(path, output_type="ts", window_size=2, batch_size=2, cache=True)
    train, val, test = loader.split()
    assert loader.cache_nbytes == 0
    for part in (train, val):
        assert sum(len(x) for x, _ in part) == part.sample_count
    with pytest.raises(ValueError, match="line 101"):
        next(iter(test))
    assert test.cache_nbytes == 0
    assert next(iter(train))[0][0, 0, 0] == 0


def test_file_changes_replace_only_unsplit_snapshots(tmp_path):
    path = tmp_path / "numbers.csv"
    path.write_text("x\n1\n2\n3\n4\n5\n")
    loader = DataLoader(path, output_type="ts", window_size=1, batch_size=1, cache=True)
    train = loader.split().train
    old = iter(loader)
    assert next(old)[0].item() == next(iter(train))[0].item() == 1
    # Change the byte length even with Windows CRLF and a coarse file clock.
    path.write_text("x\n101\n102\n103\n104\n")
    assert next(iter(loader))[0].item() == 101
    assert next(old)[0].item() == 2
    with pytest.raises(ValueError, match="changed after splitting"):
        next(iter(train))
    path.unlink()
    with pytest.raises(FileNotFoundError):
        next(iter(loader))


def test_same_size_edit_with_changed_timestamp(tmp_path):
    path = tmp_path / "numbers.csv"
    path.write_text("x\n1\n2\n")
    loader = DataLoader(path, output_type="ts", window_size=1, cache=True)
    assert next(iter(loader))[0].item() == 1
    before = path.stat()
    path.write_text("x\n3\n4\n")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 2_000_000_000))
    assert next(iter(loader))[0].item() == 3


def test_cache_build_requires_stable_stamp(prices, monkeypatch):
    from candle_maker import _loader

    stamps = iter([(1, 2, 3, 4), (1, 2, 3, 5)])
    loader = DataLoader(prices, cache=True)
    with monkeypatch.context() as m:
        m.setattr(_loader, "_stamp", lambda path: next(stamps))
        with pytest.raises(ValueError, match="changed while caching"):
            next(iter(loader))
    assert loader.cache_nbytes == 0
    compare(loader, replace(loader, cache=False))


def test_cache_concurrent_first_use_and_pickle(prices, monkeypatch):
    loader = DataLoader(prices, cache=True, output_type="ts", window_size=6, batch_size=3)
    calls = []
    original = DataLoader._open_stream

    def track(self, **kwargs):
        calls.append(self)
        return original(self, **kwargs)

    monkeypatch.setattr(DataLoader, "_open_stream", track)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: sum(len(x) for x, _ in loader), range(8)))
    assert results == [65] * 8
    assert calls == [loader]
    clone = pickle.loads(pickle.dumps(loader))
    assert clone == loader and clone.cache_nbytes == 0
    compare(clone, loader)
    assert len(calls) == 2


def test_stride_gap_validation_and_retry(tmp_path):
    path = tmp_path / "values.csv"
    loader = DataLoader(path, output_type="ts", cache=True, window_size=1, stride=4, batch_size=1)
    path.write_text("x\n1\n2\nbad\n4\n5\n6\n")
    with pytest.raises(ValueError, match="line 4"):
        next(iter(loader))
    assert loader.cache_nbytes == 0
    path.write_text("x\n1\n2\n3\n4\n5\n6\n")
    assert [x.item() for x, _ in loader] == [1, 5]
    assert loader.cache_nbytes == 4 * 8


def test_generic_line_forecast(tmp_path):
    path = tmp_path / "sensors.csv"
    path.write_text("a,b,c\n" + "".join(f"{i},{i + 1},{i * 3}\n" for i in range(24)))
    loader = DataLoader(path, cache=True, output_type="both", image_window="both",
                        window_size=4, horizon=3, plot_type="line", line_columns=["c", "a"],
                        feature_columns=["b", "c"], target_columns="b", batch_size=4)
    for _ in range(2):
        compare(loader, replace(loader, cache=False))
    with pytest.raises(ValueError, match="requires open"):
        next(loader.iter_ohlc())
    compare(loader, replace(loader, cache=False))


@pytest.mark.parametrize("records", ["", "1\n", "1\n2\n3\n"])
def test_short_and_empty(tmp_path, records):
    path = tmp_path / "values.csv"
    path.write_text("x\n" + records)
    loader = DataLoader(path, output_type="ts", cache=True, window_size=3)
    assert list(loader) == list(loader) == []
    assert all(list(p) == list(p) == [] for p in loader.split())


def test_cache_boolean(prices):
    with pytest.raises(TypeError, match="cache"):
        DataLoader(prices, cache="yes")
    stream = DataLoader(prices)
    assert stream.cache is False
    stream.clear_cache()
    assert replace(stream, cache=np.bool_(True)).cache is True

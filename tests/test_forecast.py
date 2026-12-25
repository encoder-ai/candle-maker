from dataclasses import replace

import numpy as np
import pytest

from candle_maker import DataLoader, _native, render


def write_csv(tmp_path, rows=23):
    path = tmp_path / "readings.csv"
    data = np.arange(rows * 3, dtype=np.float64).reshape(rows, 3)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        stream.write("time, A ,b,C,note\r\n")
        for i, (a, b, c) in enumerate(data):
            stream.write(f'2024-01-01T{i:02}:00Z,"{a}",{b},{c},"ignore,me"\r\n')
    return path, data


@pytest.mark.parametrize("size,horizon,stride,batch", [
    (1, 1, 1, 1), (2, 6, 1, 4), (7, 2, 3, 2), (4, 1, 5, 3),
    (2, 2, 6, 2), (1, 2, 100, 4), (19, 4, 1, 2), (19, 5, 1, 1),
])
@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("drop", [False, True])
def test_pairs_match_independent_slices(tmp_path, size, horizon, stride, batch, reuse, drop):
    path, rows = write_csv(tmp_path)
    loader = DataLoader(
        path, output_type="ts", window_size=size, horizon=horizon, stride=stride,
        batch_size=batch, reuse_buffer=reuse, drop_last=drop,
        feature_columns=["c", "A"], target_columns=(" B ", "c"), time_column="time",
    )
    starts = list(range(0, len(rows) - size - horizon + 1, stride))
    if drop:
        starts = starts[:len(starts) // batch * batch]
    batches = [starts[i:i + batch] for i in range(0, len(starts), batch)]
    for (x, y), indices in zip(loader, batches, strict=True):
        assert x.shape == (len(indices), size, 2)
        assert y.shape == (len(indices), horizon, 2)
        assert not np.shares_memory(x, y)
        for array in (x, y):
            assert array.dtype == np.float64 and array.flags.c_contiguous
        np.testing.assert_array_equal(x, [rows[i:i + size, [2, 0]] for i in indices])
        np.testing.assert_array_equal(y, [rows[i + size:i + size + horizon, [1, 2]] for i in indices])


def test_defaults_and_image_equivalence(tmp_path):
    path = tmp_path / "prices.csv"
    path.write_text("open,high,low,close\n1,4,0,3\n3,5,2,4\n4,6,3,5\n")
    prices = np.array([[1, 4, 0, 3], [3, 5, 2, 4], [4, 6, 3, 5]], dtype=float)
    loader = DataLoader(path, window_size=2)
    assert loader.output_type == "image"
    images = next(iter(loader))
    np.testing.assert_array_equal(images, render([prices[:2], prices[1:]], 128, 128))
    np.testing.assert_array_equal(images, next(iter(replace(loader, output_type="image"))))
    [(x, y)] = list(replace(loader, output_type="ts"))
    np.testing.assert_array_equal(x, prices[None, :2])
    np.testing.assert_array_equal(y, prices[None, 2:])


@pytest.mark.parametrize("reuse", [False, True])
def test_univariate_batches_and_iterator_ownership(tmp_path, reuse):
    path, rows = write_csv(tmp_path, 7)
    loader = DataLoader(path, output_type="ts", window_size=2, batch_size=2,
                              feature_columns="a", reuse_buffer=reuse)
    one, two = iter(loader), iter(loader)
    x1, y1 = next(one)
    reference = next(two)
    assert x1.shape == (2, 2, 1) and y1.shape == (2, 1, 1)
    x1.fill(88)
    y1.fill(99)
    x2, y2 = next(one)
    assert np.shares_memory(x1, x2) == reuse
    assert np.shares_memory(y1, y2) == reuse
    np.testing.assert_array_equal(x2[0], rows[2:4, :1])
    np.testing.assert_array_equal(y2[:, 0], rows[4:6, :1])
    x3, y3 = next(one)
    assert x3.shape == (1, 2, 1) and y3.shape == (1, 1, 1)
    np.testing.assert_array_equal(x3[0], rows[4:6, :1])
    np.testing.assert_array_equal(y3[0], rows[6:, :1])
    if not reuse:
        assert (x1 == 88).all() and (y1 == 99).all()
    np.testing.assert_array_equal(reference[0][0], rows[:2, :1])
    np.testing.assert_array_equal(reference[1][:, 0], rows[2:4, :1])
    assert [len(x) for x, _ in loader] == [2, 2, 1]


def test_only_selected_columns_and_no_time_sorting(tmp_path):
    path = tmp_path / "sensors.csv"
    path.write_text("when,temp,label,junk\n2024-01-03,1,7,nan\n\n2024-01-01,2,9,bad\n")
    loader = DataLoader(path, output_type="ts", window_size=1, time_column="when",
                              feature_columns="temp", target_columns="label")
    [(x, y)] = list(loader)
    np.testing.assert_array_equal(x, [[[1]]])
    np.testing.assert_array_equal(y, [[[9]]])
    with pytest.raises(ValueError, match="iter_ohlc"):
        next(loader.iter_ohlc())


@pytest.mark.parametrize("bad", ["NaN", "inf", "", "abc"])
def test_invalid_target_preserves_reused_outputs(tmp_path, bad):
    path = tmp_path / "bad.csv"
    path.write_text(f"a,b\n1,2\n2,3\n3,4\n4,{bad}\n")
    loader = DataLoader(path, output_type="ts", window_size=2, batch_size=1,
                              feature_columns="a", target_columns="b", reuse_buffer=True)
    stream = iter(loader)
    x, y = next(stream)
    with pytest.raises(ValueError, match=r"bad.csv, line 5: .*column 2"):
        next(stream)
    np.testing.assert_array_equal(x, [[[1], [2]]])
    np.testing.assert_array_equal(y, [[[4]]])


@pytest.mark.parametrize("settings,error", [
    ({"output_type": "raw"}, ValueError), ({"output_type": None}, TypeError),
    ({"output_type": "TS-TS"}, ValueError), ({"output_type": "TS-Image"}, ValueError),
    ({"horizon": 0}, ValueError), ({"horizon": -1}, ValueError),
    ({"horizon": True}, TypeError), ({"horizon": 1.2}, TypeError),
    ({"feature_columns": []}, ValueError), ({"feature_columns": ["a", " A "]}, ValueError),
    ({"target_columns": " "}, ValueError), ({"target_columns": [1]}, TypeError),
    ({"target_columns": {"a"}}, TypeError), ({"time_column": "Close"}, ValueError),
    ({"use_axis": True}, ValueError), ({"output_type": "image", "image_window": "horizon"}, ValueError),
    ({"output_type": "image", "target_columns": "close"}, ValueError),
])
def test_invalid_options_before_open(settings, error):
    with pytest.raises(error):
        DataLoader("missing.csv", **{"output_type": "ts", **settings})


def test_validates_header_and_missing_targets(tmp_path):
    path = tmp_path / "data.csv"
    loader = DataLoader(path, output_type="ts", feature_columns="v", target_columns="y")
    for header in ("v,Y,y", "v,temp"):
        path.write_text(header + "\n")
        with pytest.raises(ValueError, match="line 1: .*'y'"):
            list(loader)
    path.write_text("v,y\n")
    assert list(loader) == []


def test_native_forecast_validates_shapes_before_writing(tmp_path):
    path, _ = write_csv(tmp_path, 4)
    stream = _native.CsvStream(path, 2, 2, 1, False, None, (1, ["a", "c"], ["b"]))
    assert stream.advance() == 2
    x = np.full((2, 2, 2), 99.0)
    y = np.full((2, 1, 2), 88.0)
    with pytest.raises(ValueError, match="contiguous"):
        stream.forecast_into(x, y)
    assert (x == 99).all() and (y == 88).all()
    with pytest.raises(ValueError, match="image"):
        stream.ohlc()
    with pytest.raises(ValueError, match="image"):
        stream.render(64, 128, False)
    with pytest.raises(ValueError, match="too large"):
        _native.CsvStream(path, 2, 2, 1, False, None, (np.iinfo(np.uintp).max, ["a"], ["b"]))

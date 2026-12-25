from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np
import pytest

from candle_maker import DataLoader, render


FORMATS = [
    ("ts", None, "ts", "ts"),
    ("image", "lookback", "image", "ts"),
    ("image", "horizon", "ts", "image"),
    ("image", "both", "image", "image"),
    ("both", "lookback", "both", "ts"),
    ("both", "horizon", "ts", "both"),
    ("both", "both", "both", "both"),
]


def write_prices(path, count, change_from=None):
    records, rows = [], []
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        out.write("volume, Close,low,date,Open,high,note\n")
        for i in range(count):
            op = 100 + i
            close = op + (-1) ** i
            dt = datetime(2024, 1, 1) + timedelta(hours=i)
            if change_from is not None and i >= change_from:
                op *= 100
                close = op - (-1) ** i
                dt += timedelta(days=31)
            rows.append([op, op + 2, op - 2, close, i * 0.5])
            records.append(dict(open=op, high=op+2, low=op-2, close=close, time=dt))
            out.write(f'{i * 0.5},{close},{op - 2},{dt},{op},{op + 2},"ignore,me"\n')
    return np.array(rows), records


def assert_side(actual, kind, expected, candles):
    if kind == "both":
        assert isinstance(actual, tuple)
        ts, image = actual
    else:
        assert isinstance(actual, np.ndarray)
        ts = image = actual
    if kind != "image":
        assert ts.dtype == np.float64 and ts.flags.c_contiguous
        np.testing.assert_array_equal(ts, expected)
    if kind != "ts":
        assert image.dtype == np.uint8 and image.flags.c_contiguous
        np.testing.assert_array_equal(image, render(candles, 80, 192, use_axis=True))


@pytest.mark.parametrize("mode,window,x_kind,y_kind", FORMATS)
@pytest.mark.parametrize("reuse,drop", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("stride", [1, 4, 9])
def test_supervised_slices_and_dated_images(tmp_path, mode, window, x_kind, y_kind, reuse, drop, stride):
    path = tmp_path / "prices.csv"
    data, records = write_prices(path, 53)
    loader = DataLoader(
        path, output_type=mode, image_window=window, horizon=2, window_size=5,
        feature_columns=["volume", "CLOSE"], target_columns=["low", "volume"],
        use_axis=mode != "ts", time_column="date", height=80, width=192,
        stride=stride, batch_size=3, drop_last=drop, reuse_buffer=reuse,
    )
    assert loader.resolve_columns() == (("volume", "Close"), ("low", "volume"))
    starts = np.arange(0, len(data) - 6, stride)
    if drop:
        starts = starts[:len(starts) // 3 * 3]
    batches = [starts[i:i+3] for i in range(0, len(starts), 3)]
    for (x, y), indices in zip(loader, batches, strict=True):
        past = data[indices[:, None] + np.arange(5)]
        future = data[indices[:, None] + 5 + np.arange(2)]
        assert_side(x, x_kind, past[:, :, [4, 3]], [records[i:i+5] for i in indices])
        assert_side(y, y_kind, future[:, :, [2, 4]], [records[i+5:i+7] for i in indices])
    if mode != "ts":
        for name, offsets in [("lookback", np.arange(5)), ("horizon", np.arange(5, 7))]:
            for raw, indices in zip(loader.iter_ohlc(name), batches, strict=True):
                np.testing.assert_array_equal(raw, data[indices[:, None] + offsets, :4])


def arrays(side):
    return side if isinstance(side, tuple) else (side,)


@pytest.mark.parametrize("mode,window,x_kind,y_kind", FORMATS)
def test_future_prices_and_dates_cannot_change_inputs(tmp_path, mode, window, x_kind, y_kind):
    path = tmp_path / "prices.csv"
    other = tmp_path / "changed.csv"
    write_prices(path, 12)
    write_prices(other, 12, change_from=7)
    loader = DataLoader(path, output_type=mode, image_window=window, window_size=7,
                        horizon=5, use_axis=mode != "ts", time_column="date")
    (x, y), = loader
    (new_x, new_y), = replace(loader, path=other)
    for a, b in zip(arrays(x), arrays(new_x), strict=True):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(arrays(y), arrays(new_y), strict=True):
        assert not np.array_equal(a, b)


@pytest.mark.parametrize("mode,window,x_kind,y_kind", FORMATS)
@pytest.mark.parametrize("reuse", [False, True])
def test_split_boundaries_and_buffer_ownership(tmp_path, mode, window, x_kind, y_kind, reuse):
    path = tmp_path / "prices.csv"
    data, _ = write_prices(path, 104)
    loader = DataLoader(path, output_type=mode, image_window=window, window_size=2, horizon=4,
                        height=20, width=32, batch_size=3, reuse_buffer=reuse)
    parts = loader.split((0.6, 0.2, 0.2), gap=2)
    for part, lo, hi in zip(parts, [0, 62, 84], [60, 82, 104], strict=True):
        assert part.row_range == range(lo, hi)
        assert part.sample_count == hi - lo - 5
        index = lo
        previous = None
        for x, y in part:
            n = len(arrays(x)[0])
            rows = data[index + np.arange(n)[:, None] + np.arange(6), :4]
            for side, kind, raw in [(x, x_kind, rows[:, :2]), (y, y_kind, rows[:, 2:])]:
                if kind != "image":
                    np.testing.assert_array_equal(arrays(side)[0], raw)
                if kind != "ts":
                    np.testing.assert_array_equal(arrays(side)[-1], render(raw, 20, 32))
            current = arrays(x) + arrays(y)
            for i, a in enumerate(current):
                assert all(not np.shares_memory(a, b) for b in current[:i])
                if previous:
                    assert np.shares_memory(a, previous[i]) == reuse
            previous = current
            index += n
        assert index == hi - 5
        fresh = next(iter(part))
        for a, b in zip(previous, arrays(fresh[0]) + arrays(fresh[1]), strict=True):
            assert not np.shares_memory(a, b)


def test_defaults_and_explicit_one_step_image_forecasts(tmp_path):
    path = tmp_path / "prices.csv"
    data, _ = write_prices(path, 4)
    legacy = DataLoader(path, window_size=3)
    assert next(iter(legacy)).shape == (2, 128, 128, 3)
    (image, y), = replace(legacy, horizon=1, target_columns="close")
    np.testing.assert_array_equal(image, render(data[None, :3, :4], 128, 128))
    np.testing.assert_array_equal(y, data[None, 3:, 3:4])
    ((x, image2), y2), = replace(legacy, output_type="both")
    np.testing.assert_array_equal(x, data[None, :3, :4])
    np.testing.assert_array_equal(image, image2)
    np.testing.assert_array_equal(y2, data[None, 3:, :4])
    assert list(replace(legacy, horizon=2)) == []
    with pytest.raises(ValueError, match="horizon"):
        next(legacy.iter_ohlc("horizon"))


@pytest.mark.parametrize("mode", ["image", "both"])
def test_images_always_require_valid_ohlc(tmp_path, mode):
    path = tmp_path / "data.csv"
    loader = DataLoader(path, output_type=mode, horizon=1, window_size=1,
                        image_window="both", feature_columns="other")
    path.write_text("other\n1\n2\n")
    with pytest.raises(ValueError, match="image mode requires"):
        list(loader)
    path.write_text("open,high,low,close,other\n1,2,0,1,7\n1,2,0,3,8\n")
    with pytest.raises(ValueError, match="line 3: invalid OHLC"):
        list(loader)


@pytest.mark.parametrize("mode,window,error", [
    ("ts", "lookback", ValueError), ("image", "both", ValueError),
    ("both", "past", ValueError), ("image", True, TypeError),
])
def test_invalid_image_windows(mode, window, error):
    with pytest.raises(error):
        DataLoader("missing.csv", output_type=mode, image_window=window)

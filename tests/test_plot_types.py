from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np
import pytest

from candle_maker import DataLoader, render, render_into


KINDS = ["candle", "line", "ohlc", "hollow", "renko", "pnf"]
PRICES = np.array([[4, 9, 2, 8], [7, 9, 4, 5], [3, 5, 1, 4], [6, 8, 4, 5],
                   [5, 10, 4, 9], [9, 10, 1, 2]], dtype=float)
GRAY = [200, 200, 200]


def csv_data(path, n, change=None):
    records = []
    with path.open("w", newline="") as out:
        out.write("close,Time,extra,open,high,low\n")
        for i in range(n):
            op, hi, lo, cl = PRICES[i % len(PRICES)] + i
            date = datetime(2025, 1, 1) + timedelta(hours=i)
            if change is not None and i >= change:
                op, hi, lo, cl = 100, 1000, 0, 900 - i * 2
                date += timedelta(days=100)
            out.write(f"{cl},{date},{-i},{op},{hi},{lo}\n")
            records.append(dict(open=op, high=hi, low=lo, close=cl, time=date))
    return records


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("size", [(1, 1), (64, 112), (128, 128), (192, 384)])
def test_axes_names_and_reuse(kind, size):
    h, w = size
    data = np.tile(PRICES, (18, 1, 1))
    out = np.full((18, h, w, 3), 255, np.uint8)
    for axis in ([True, False] if h >= 64 else [False]):
        options = dict(plot_type=kind, use_axis=axis)
        result = render(data, h, w, **options)
        assert result.any()
        assert render_into(data, out, **options) is out
        np.testing.assert_array_equal(result, out)
        gray = np.all(out[0] == GRAY, axis=-1)
        if axis:
            assert gray[:7, :56].any() and gray[-7:, 55:].any()
            assert gray[8:h-22, :58].any() and gray[h-15:h-8].any()
            custom = render(data, h, w, axis_names=("Step", "USDT"), **options)
            assert not np.array_equal(result[:, :7], custom[:, :7])
            assert not np.array_equal(result[:, -7:], custom[:, -7:])
            np.testing.assert_array_equal(result[:, 8:h-22, 64:w-8],
                                          render(data, h-30, w-72, plot_type=kind))
        else:
            assert not gray.any()
            np.testing.assert_array_equal(result, render(data, h, w, axis_names=("X", "Y"), **options))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("mode,window", [
    ("image", "lookback"), ("image", "horizon"), ("image", "both"),
    ("both", "lookback"), ("both", "horizon"), ("both", "both"),
])
@pytest.mark.parametrize("reuse", [False, True])
def test_forecast_sides_on_disjoint_csv_splits(tmp_path, kind, mode, window, reuse):
    path = tmp_path / "prices.csv"
    records = csv_data(path, 120)
    options = dict(plot_type=kind, use_axis=True, axis_names=("Sample", "Rate"))
    if kind == "renko":
        options["brick_size"] = 1.5
    if kind == "pnf":
        options.update(box_size=1, reversal=2)
    loader = DataLoader(path, output_type=mode, image_window=window, horizon=3, window_size=6,
                        feature_columns="extra", target_columns="close", height=96, width=224,
                        stride=4, batch_size=3, time_column="time", reuse_buffer=reuse, **options)
    for part in loader.split():
        first = part.row_range.start
        for x, y in part:
            n = len(x[0] if isinstance(x, tuple) else x)
            starts = first + 4 * np.arange(n)
            assert starts[-1] + 9 <= part.row_range.stop
            for side, value, offset, length in [("lookback", x, 0, 6), ("horizon", y, 6, 3)]:
                selected = window in (side, "both")
                assert isinstance(value, tuple) == (selected and mode == "both")
                rows = [records[i+offset:i+offset+length] for i in starts]
                if selected:
                    actual = value[1] if mode == "both" else value
                    np.testing.assert_array_equal(actual, render(rows, 96, 224, **options))
                if mode == "both" or not selected:
                    ts = value[0] if selected else value
                    expected = -(starts[:, None] + np.arange(6)) if side == "lookback" else [
                        [r["close"] for r in row] for row in rows
                    ]
                    np.testing.assert_array_equal(ts[:, :, 0], expected)
            first += n * 4
        assert first == part.row_range.start + part.sample_count * 4


@pytest.mark.parametrize("kind", KINDS)
def test_forecast_scaling_does_not_use_future_data(tmp_path, kind):
    loader = DataLoader(tmp_path / "a.csv", plot_type=kind, output_type="both", image_window="both",
                        window_size=6, horizon=6, time_column="time", use_axis=True)
    other = replace(loader, path=tmp_path / "b.csv")
    csv_data(loader.path, 12)
    csv_data(other.path, 12, change=6)
    ((x, x_chart), (y, y_chart)), = loader
    ((x2, x_chart2), (y2, y_chart2)), = other
    np.testing.assert_array_equal(x, x2)
    np.testing.assert_array_equal(x_chart, x_chart2)
    assert not np.array_equal(y, y2)
    assert not np.array_equal(y_chart, y_chart2)


@pytest.mark.parametrize("kind", KINDS)
def test_unsupervised_and_raw_ohlc(tmp_path, kind):
    path = tmp_path / "p.csv"
    rows = csv_data(path, 15)
    loader = DataLoader(path, plot_type=kind, time_column="time", window_size=5,
                        stride=6, use_axis=True, batch_size=2)
    batch, = loader
    np.testing.assert_array_equal(batch, render([rows[:5], rows[6:11]], 128, 128,
                                                plot_type=kind, use_axis=True))
    raw, = loader.iter_ohlc()
    np.testing.assert_array_equal(raw[0], PRICES[:5] + np.arange(5)[:, None])


@pytest.mark.parametrize("kind", KINDS)
def test_extreme_flat_and_empty_batches(kind):
    limit = np.finfo(float).max
    for v in [np.array([0]), np.array([limit, -limit, 0]), np.ones(3)]:
        data = np.repeat(v[:, None], 4, axis=1)
        assert render(data, 64, 112, plot_type=kind, use_axis=True).any()
        assert render(data, 7, 11, plot_type=kind).any()
    assert render(np.empty((0, 5, 4)), 12, 12, plot_type=kind).shape == (0, 12, 12, 3)


def test_hollow_and_ohlc_geometry():
    data = np.array([[1, 10, 0, 9], [3, 10, 0, 7]])
    hollow = render(data, 101, 80, plot_type="hollow")[0]
    np.testing.assert_array_equal(hollow, render(data, 101, 80, plot_type="hollow_and_filled")[0])
    # Body is hollow even across the wick. The second close fell vs the previous close.
    assert not hollow[50, 20].any()
    assert hollow[50, 6, 1] == hollow[50, 46, 0] == 255
    bars = render(data, 101, 80, plot_type="ohlc")[0]
    assert bars[86, 10, 1] == bars[14, 30, 1] == 255
    assert not bars[86, 30].any() and not bars[14, 10].any()
    assert bars[50, 20, 1] == 255


def test_line_selects_close_and_supports_custom_channels():
    close = render(PRICES[:, 3], 70, 180, plot_type="line")
    np.testing.assert_array_equal(close, render(PRICES, 70, 180, plot_type="line"))
    multi = render(PRICES, 70, 180, plot_type="line", line_indices=[3, 0])
    np.testing.assert_array_equal(multi, render(PRICES[:, [3, 0]], 70, 180, plot_type="line"))
    assert not np.array_equal(close, multi)
    assert len(np.unique(multi.reshape(-1, 3), axis=0)) == 3


@pytest.mark.parametrize("reuse", [True, False])
def test_non_ohlc_multivariate_line_data(tmp_path, reuse):
    path = tmp_path / "sensors.csv"
    path.write_text("date,a,b,c\n" + "".join(f"2025-01-{i+1:02},{i},{3-i},{2*i}\n" for i in range(12)))
    raw = np.array([[i, 3-i, 2*i] for i in range(12)], dtype=float)
    loader = DataLoader(path, plot_type="line", window_size=4, reuse_buffer=reuse)
    np.testing.assert_array_equal(next(iter(loader))[0], render(raw[:4], 128, 128, plot_type="line")[0])
    both = replace(loader, output_type="both", image_window="both", line_columns=["c", "a"],
                   feature_columns="b", target_columns="c", horizon=3, batch_size=2)
    for i, ((x, images), (y, targets)) in enumerate(both):
        for j in range(len(x)):
            k = 2*i+j
            np.testing.assert_array_equal(x[j], raw[k:k+4, 1:2])
            np.testing.assert_array_equal(y[j], raw[k+4:k+7, 2:3])
            for actual, rows in [(images[j], raw[k:k+4]), (targets[j], raw[k+4:k+7])]:
                np.testing.assert_array_equal(actual, render(rows[:, [2, 0]], 128, 128, plot_type="line")[0])
    with pytest.raises(ValueError, match="image mode requires"):
        next(loader.iter_ohlc())


@pytest.mark.parametrize("options", [
    dict(plot_type="other"), dict(plot_type=True), dict(plot_type="pnf", reversal=0),
    dict(plot_type="renko", brick_size=-1), dict(plot_type="pnf", box_size=float("nan")),
    dict(plot_type="renko", box_size=1), dict(plot_type="ohlc", reversal=2),
    dict(axis_names=("a", "1234567890")), dict(axis_names=("A", "")), dict(axis_names=("A",)),
])
def test_bad_options_preserve_output(options):
    out = np.full((1, 64, 112, 3), 123, dtype=np.uint8)
    with pytest.raises((TypeError, ValueError)):
        render_into(PRICES, out, **options)
    with pytest.raises((TypeError, ValueError)):
        DataLoader("unused.csv", **options)
    assert (out == 123).all()


@pytest.mark.parametrize("options", [dict(plot_type="line"), dict(plot_type="renko", brick_size=1e-12),
                                     dict(plot_type="pnf", box_size=1e-16)])
def test_invalid_values_preserve_output(options):
    data = PRICES.copy()
    if options["plot_type"] == "line":
        data[-1, 3] = np.nan
    out = np.full((1, 64, 112, 3), 17, dtype=np.uint8)
    with pytest.raises(ValueError):
        render_into(data, out, **options)
    assert (out == 17).all()

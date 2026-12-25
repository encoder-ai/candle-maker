from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np
import pytest

from candle_maker import DataLoader, render, render_into


KINDS = ["candle", "ohlc", "hollow", "line", "renko", "pnf"]
DATA = np.array([[10, 16, 8, 15], [12, 14, 5, 6], [7, 11, 6, 9],
                 [11, 14, 8, 13], [14, 15, 3, 5]], dtype=float)
COLORS = dict(background_color="#1e1E2e", up_color=(7, 189, 111), down_color="#f36",
              line_color="cyan", axis_color=(232, 223, 218))
MAPPING = {
    (0, 0, 0): (30, 30, 46),
    (0, 255, 0): (7, 189, 111),
    (255, 0, 0): (255, 51, 102),
    (72, 185, 255): (0, 255, 255),
    (200, 200, 200): (232, 223, 218),
}


def recolor(default):
    result = np.empty_like(default)
    covered = np.zeros(default.shape[:-1], dtype=bool)
    for old, new in MAPPING.items():
        mask = np.all(default == old, axis=-1)
        result[mask] = new
        covered |= mask
    assert covered.all()
    return result


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("axis", [True, False])
def test_custom_rgb_changes_only_the_palette(kind, axis):
    options = dict(plot_type=kind, use_axis=axis)
    expected = recolor(render(DATA, 129, 263, **options))
    data = np.tile(DATA, (17, 1, 1))
    images = render(data, 129, 263, **options, **COLORS)
    np.testing.assert_array_equal(images, np.repeat(expected, 17, axis=0))
    out = np.empty_like(images)
    for colors in [dict(background_color="white"), COLORS, {}, COLORS]:
        assert render_into(data, out, **options, **colors) is out
        np.testing.assert_array_equal(out, render(data, 129, 263, **options, **colors))
    np.testing.assert_array_equal(out, images)
    present = {tuple(p) for p in images[0].reshape(-1, 3)}
    assert ((232, 223, 218) in present) == axis
    if kind == "line":
        assert (0, 255, 255) in present
    else:
        assert {(7, 189, 111), (255, 51, 102)} <= present


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("reuse", [True, False])
def test_dated_csv_and_supervised_splits_keep_colors(tmp_path, kind, reuse):
    path = tmp_path / "prices.csv"
    records = []
    with path.open("w", newline="") as stream:
        stream.write("time,open,high,low,close\n")
        for i in range(72):
            t = datetime(2026, 1, 1) + timedelta(hours=i)
            op, hi, lo, cl = DATA[i % len(DATA)] + i
            records.append(dict(open=op, high=hi, low=lo, close=cl, time=t))
            stream.write(f"{t},{op},{hi},{lo},{cl}\n")
    options = dict(plot_type=kind, use_axis=True, axis_names=("Sample", "Price"))
    loader = DataLoader(path, window_size=5, batch_size=3, stride=2, height=96, width=208,
                        time_column="time", reuse_buffer=reuse, **options, **COLORS)
    expected = render([records[i:i+5] for i in (0, 2, 4)], 96, 208, **options)
    np.testing.assert_array_equal(next(iter(loader)), recolor(expected))
    supervised = replace(loader, output_type="both", horizon=5, image_window="both")
    for part in supervised.split():
        start = part.row_range.start
        for (x, x_images), (y, y_images) in part:
            indices = start + 2 * np.arange(len(x))
            for ts, images, offset in [(x, x_images, 0), (y, y_images, 5)]:
                samples = [records[i+offset:i+offset+5] for i in indices]
                expected = render(samples, 96, 208, **options)
                np.testing.assert_array_equal(images, recolor(expected))
                np.testing.assert_array_equal(ts[:, :, 3], [[r["close"] for r in s] for s in samples])
            start += 2 * len(x)
        assert start == part.row_range.start + 2 * part.sample_count


@pytest.mark.parametrize("kind", ["renko", "pnf"])
def test_flat_movement_dash_uses_line_color(kind):
    result = render(np.ones((4, 4)), 12, 17, plot_type=kind,
                    background_color="WHITE", line_color="purple")
    assert {tuple(p) for p in result.reshape(-1, 3)} == {(255, 255, 255), (128, 0, 128)}


def test_hollow_interior_removes_the_wick_on_light_background():
    image = render(DATA[:1], 101, 121, plot_type="hollow", background_color="white", up_color="black")[0]
    np.testing.assert_array_equal(image[50, 60], [255, 255, 255])
    np.testing.assert_array_equal(image[10, 60], [0, 0, 0])


def test_line_palette_cycles_in_selection_order_and_survives_csv(tmp_path):
    path = tmp_path / "series.csv"
    path.write_text("a,b,c\n1,2,3\n1,2,3\n1,2,3\n")
    options = dict(plot_type="line", line_color=("#123", (99, 0, np.uint8(12))), background_color="white")
    data = np.tile([1, 2, 3], (3, 1))
    result = render(data, 101, 101, **options)
    actual = next(iter(DataLoader(path, window_size=3, height=101, width=101, **options)))
    np.testing.assert_array_equal(actual, result)
    np.testing.assert_array_equal(result[0, [5, 50, 95], 50], [[17, 34, 51], [99, 0, 12], [17, 34, 51]])
    single = render(data, 101, 101, plot_type="line", line_color="blue")
    assert {tuple(p) for p in single.reshape(-1, 3)} == {(0, 0, 0), (0, 0, 255)}


@pytest.mark.parametrize("name", ["background_color", "up_color", "down_color", "axis_color", "line_color"])
@pytest.mark.parametrize("value,error", [
    ("#g12", ValueError), ("#1234", ValueError), ("#112233ff", ValueError),
    ("transparent", ValueError), ((1, 2), ValueError), ((-1, 1, 2), ValueError),
    ((1, 256, 2), ValueError), ((True, 1, 2), TypeError), ((0, 0.5, 2), TypeError),
    (42, TypeError), ([], TypeError), ((), ValueError),
])
def test_invalid_colors_fail_before_writing_or_opening(name, value, error):
    out = np.full((1, 64, 112, 3), 91, np.uint8)
    args = {name: value}
    with pytest.raises(error, match=name):
        render_into(DATA, out, **args)
    assert (out == 91).all()
    with pytest.raises(error, match=name):
        DataLoader("missing.csv", **args)


def test_colors_require_an_image_output():
    with pytest.raises(ValueError, match="colors"):
        DataLoader("missing.csv", output_type="ts", background_color="white")
    with pytest.raises(ValueError, match="line_color"):
        render(DATA, 128, 128, plot_type="line", line_color=("white", "invalid"))

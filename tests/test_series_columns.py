"""Non-OHLC forecasts use the same Rust windowing path as candle data."""

from dataclasses import replace

import numpy as np
import pytest

from candle_maker import DataLoader


ETT_COLUMNS = ("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT")


def ett_file(tmp_path):
    path = tmp_path / "readings.csv"
    # Synthetic values with the ETTm1 schema. No local dataset needed in CI.
    values = np.arange(17 * 7, dtype=float).reshape(17, 7) - 30
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        stream.write("date," + ",".join(ETT_COLUMNS) + "\r\n")
        for i, row in enumerate(values):
            stream.write(f"2016-07-01 {i // 4:02}:{15 * (i % 4):02}:00," +
                         ",".join(map(str, row)) + "\r\n")
    return path, values


@pytest.mark.parametrize("targets,indices", [
    (None, list(range(7))), ("ot", [6]), (["OT", "hull"], [6, 1]),
])
@pytest.mark.parametrize("time", [None, "DATE"])
@pytest.mark.parametrize("reuse", [False, True])
def test_multivariate_defaults_and_horizon(tmp_path, targets, indices, time, reuse):
    path, values = ett_file(tmp_path)
    loader = DataLoader(path, output_type="ts", window_size=4, horizon=3, stride=2,
                        batch_size=4, time_column=time, target_columns=targets, reuse_buffer=reuse)
    assert loader.resolve_columns() == (ETT_COLUMNS, tuple(ETT_COLUMNS[i] for i in indices))
    sizes = []
    for x, y in loader:
        starts = range(sum(sizes) * 2, (sum(sizes) + len(x)) * 2, 2)
        np.testing.assert_array_equal(x, [values[i:i + 4] for i in starts])
        np.testing.assert_array_equal(y, [values[i + 4:i + 7, indices] for i in starts])
        sizes.append(len(x))
    assert sizes == [4, 2]
    assert [len(x) for x, _ in replace(loader, drop_last=True)] == [4]


def test_explicit_features_override_inference(tmp_path):
    path, values = ett_file(tmp_path)
    single = DataLoader(path, output_type="ts", window_size=2, feature_columns="ot")
    assert single.resolve_columns() == (("OT",), ("OT",))
    [(x, y)] = list(single)
    np.testing.assert_array_equal(x[:, 0], values[:-2, 6:])
    np.testing.assert_array_equal(y[:, 0], values[2:, 6:])
    separate = DataLoader(path, output_type="ts", window_size=2,
                          feature_columns=["LUFL", "HUFL"], target_columns="OT")
    assert separate.resolve_columns() == (("LUFL", "HUFL"), ("OT",))
    [(x, y)] = list(separate)
    np.testing.assert_array_equal(x[:, 0], values[:-2, [4, 0]])
    np.testing.assert_array_equal(y[:, 0], values[2:, 6:])


@pytest.mark.parametrize("time", ["Time", "DATE", " Datetime ", "timestamp"])
def test_conventional_time_names_are_excluded_but_only_validated_if_selected(tmp_path, time):
    path = tmp_path / "meter.csv"
    path.write_text(f"power,{time},voltage\n-1,0,9\n3,1,7\n")
    loader = DataLoader(path, output_type="ts", window_size=1)
    assert loader.resolve_columns() == (("power", "voltage"), ("power", "voltage"))
    [(x, y)] = list(loader)
    np.testing.assert_array_equal(x, [[[-1, 9]]])
    np.testing.assert_array_equal(y, [[[3, 7]]])
    with pytest.raises(ValueError, match="line 2"):
        list(replace(loader, time_column=time))
    numeric_time = replace(loader, feature_columns=time)
    assert next(iter(numeric_time))[1].item() == 1


def test_custom_time_name_and_lazy_header_resolution(tmp_path):
    path = tmp_path / "only.csv"
    loader = DataLoader(path, output_type="ts", time_column="observed", window_size=1)
    with pytest.raises(FileNotFoundError):
        loader.resolve_columns()
    path.write_text("observed,speed\n2024-01-03,1\n2024-01-01,2\n")
    assert loader.resolve_columns() == (("speed",), ("speed",))
    assert next(iter(loader))[1].item() == 2
    path.write_text("observed,flow,temp\n")
    assert loader.resolve_columns() == (("flow", "temp"), ("flow", "temp"))
    assert list(loader) == []


@pytest.mark.parametrize("header", ["date", "date,,OT", "OT,ot", "date,OT, OT "])
def test_ambiguous_or_empty_inferred_columns_are_invalid(tmp_path, header):
    path = tmp_path / "bad.csv"
    path.write_text(header + "\n")
    with pytest.raises(ValueError, match="line 1"):
        DataLoader(path, output_type="ts").resolve_columns()


def test_explicit_columns_can_skip_text_metadata_but_inference_never_hides_bad_data(tmp_path):
    path = tmp_path / "sensors.csv"
    path.write_text("site,temperature\nroof,2\nroof,3\n")
    loader = DataLoader(path, output_type="ts", window_size=1)
    with pytest.raises(ValueError, match="line 2: .*site"):
        next(iter(loader))
    assert next(iter(replace(loader, feature_columns="temperature")))[1].item() == 3
    path.write_text("count,temperature\n1,2\n2,3\n3,nan\n")
    with pytest.raises(ValueError, match="line 4: .*temperature"):
        list(loader)


def test_candles_keep_canonical_order_and_other_series_cannot_render(tmp_path):
    path, _ = ett_file(tmp_path)
    loader = DataLoader(path, output_type="image", window_size=2)
    for iterator in [iter(loader), loader.iter_ohlc()]:
        with pytest.raises(ValueError, match="image mode requires .*output_type='ts'"):
            next(iterator)
    with pytest.raises(ValueError, match="output_type='ts'"):
        loader.resolve_columns()
    path.write_text("volume, CLOSE ,low,Open,HIGH,note\n12,2,0,1,3,x\n11,4,1,2,5,y\n")
    prices = DataLoader(path, output_type="ts", window_size=1)
    assert prices.resolve_columns() == (("Open", "HIGH", "low", "CLOSE"),) * 2
    [(x, y)] = list(prices)
    np.testing.assert_array_equal(x, [[[1, 3, 0, 2]]])
    np.testing.assert_array_equal(y, [[[2, 5, 1, 4]]])
    assert next(iter(loader)).shape == (1, 128, 128, 3)


def test_partial_ohlc_is_a_numeric_series_only(tmp_path):
    path = tmp_path / "returns.csv"
    path.write_text("close,open\n-7,1\n3,8\n")
    [(x, y)] = list(DataLoader(path, output_type="ts", window_size=1))
    np.testing.assert_array_equal(x, [[[-7, 1]]])
    np.testing.assert_array_equal(y, [[[3, 8]]])
    with pytest.raises(ValueError, match="image mode requires"):
        list(DataLoader(path))

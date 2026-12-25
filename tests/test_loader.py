from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from candle_maker import CandleDataLoader, render


def prices_file(tmp_path, count=17):
    path = tmp_path / "prices.csv"
    data = np.array([(i, i + 2, i - 2, i + (-1) ** i) for i in range(count)], dtype=float)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        stream.write("note, CLOSE ,low,Open,HIGH,open_time\r\n")
        for i, (op, high, low, close) in enumerate(data):
            stream.write(f'"a,b",{close},{low},{op},"{high}",2024-01-02T{i:02}:00:00Z\r\n')
    return path, data


@pytest.mark.parametrize("size,stride,batch", [
    (1, 1, 4), (5, 1, 1), (6, 2, 3), (4, 4, 3), (2, 5, 3), (3, 10, 4),
    (17, 1, 32), (18, 1, 1), (3, 2, 2),
])
@pytest.mark.parametrize("drop", [False, True])
def test_windows_match_slices_across_batches(tmp_path, size, stride, batch, drop):
    path, data = prices_file(tmp_path)
    loader = CandleDataLoader(str(path), window_size=size, stride=stride, batch_size=batch,
                              height=13, width=19, drop_last=drop)
    windows = [data[i:i + size] for i in range(0, len(data) - size + 1, stride)]
    if drop:
        windows = windows[:len(windows) // batch * batch]
    expected = [np.stack(windows[i:i + batch]) for i in range(0, len(windows), batch)]
    raw = list(loader.iter_ohlc())
    images = list(loader)
    assert len(images) == len(raw) == len(expected)
    for ohlc, actual, reference in zip(raw, images, expected):
        assert ohlc.flags.c_contiguous and ohlc.dtype == np.float64
        np.testing.assert_array_equal(ohlc, reference)
        assert actual.flags.c_contiguous and actual.dtype == np.uint8
        np.testing.assert_array_equal(actual, render(reference, 13, 19))


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("timed", [False, True])
@pytest.mark.parametrize("stride", [1, 5])
def test_axes_match_dictionary_input_including_final_batch(tmp_path, reuse, timed, stride):
    path, data = prices_file(tmp_path)
    loader = CandleDataLoader(path, window_size=3, batch_size=2, stride=stride, width=384,
                              use_axis=True, time_column="Open_Time" if timed else None,
                              reuse_buffer=reuse)
    records = []
    for i, values in enumerate(data):
        record = dict(zip(("open", "high", "low", "close"), values))
        if timed:
            record["time"] = datetime(2024, 1, 2, i, tzinfo=timezone.utc)
        records.append(record)
    expected = render([records[i:i + 3] for i in range(0, len(data) - 2, stride)],
                      128, 384, use_axis=True)
    actual = np.concatenate([batch.copy() for batch in loader])
    np.testing.assert_array_equal(actual, expected)


def test_datetime_precision_and_timezone_conversion(tmp_path):
    path = tmp_path / "ticks.csv"
    path.write_text("open,high,low,close,time\n2,5,1,3,2024-02-29 01:02:03.123456+03:30\n")
    loader = CandleDataLoader(path, window_size=1, use_axis=True, time_column="time", width=512)
    offset = timezone(timedelta(hours=3, minutes=30))
    record = dict(open=2, high=5, low=1, close=3, time=datetime(2024, 2, 29, 1, 2, 3, 123456, offset))
    np.testing.assert_array_equal(next(iter(loader)), render([record], 128, 512, use_axis=True))


@pytest.mark.parametrize("reuse", [True, False])
def test_storage_lifetime_and_independent_iterators(tmp_path, reuse):
    path, data = prices_file(tmp_path, 5)
    loader = CandleDataLoader(path, window_size=1, batch_size=2, reuse_buffer=reuse)
    a, b = iter(loader), iter(loader)
    first, other = next(a), next(b)
    assert not np.shares_memory(first, other)
    first[:] = 77
    second = next(a)
    assert np.shares_memory(first, second) == reuse
    np.testing.assert_array_equal(second, render(data[2:4, None], 128, 128))
    last = next(a)
    assert len(last) == 1 and np.shares_memory(first, last) == reuse
    np.testing.assert_array_equal(last, render(data[-1:], 128, 128))
    if not reuse:
        assert np.all(first == 77)
    np.testing.assert_array_equal(other, render(data[:2, None], 128, 128))
    assert [len(x) for x in loader] == [2, 2, 1]


def test_lazy_open_and_invalid_next_batch_preserves_buffer(tmp_path):
    path = tmp_path / "input.csv"
    loader = CandleDataLoader(path, window_size=2, batch_size=2, reuse_buffer=True)
    with pytest.raises(FileNotFoundError):
        next(iter(loader))
    path.write_text("open,high,low,close\n\n" + "1,3,0,2\n" * 3 + "1,3,0,4\n")
    stream = iter(loader)
    images = next(stream)
    before = images.copy()
    with pytest.raises(ValueError, match=r"input.csv, line 6: invalid OHLC"):
        next(stream)
    np.testing.assert_array_equal(images, before)


@pytest.mark.parametrize("header,body,line", [
    ("", "", 0),
    ("open,high,low", "", 1),
    ("open,high,low,close,OPEN", "", 1),
    ("open,high,low,close", "1,2,0\n", 2),
    ("open,high,low,close", "1,2,0,bad\n", 2),
    ("open,high,low,close", "1,inf,0,2\n", 2),
    ("open,high,low,close", "nan,2,0,2\n", 2),
    ("open,high,low,close", '1,2,0,"2\n', 2),
])
def test_csv_diagnostics(tmp_path, header, body, line):
    path = tmp_path / "input.csv"
    path.write_text(header + "\n" + body if header else "")
    with pytest.raises(ValueError, match=rf"input.csv, line {line}:"):
        list(CandleDataLoader(path))


@pytest.mark.parametrize("use_axis", [True, False])
def test_explicit_times_are_validated_across_batches(tmp_path, use_axis):
    path = tmp_path / "input.csv"
    path.write_text("time,open,high,low,close\n2024-01-01T10:00,1,2,0,2\n2024-01-01T11:00Z,1,2,0,2\n")
    loader = CandleDataLoader(path, window_size=1, batch_size=1, use_axis=use_axis, time_column="time")
    with pytest.raises(ValueError, match="line 3: .*mix naive"):
        list(loader)
    path.write_text("time,open,high,low,close\nbad,1,2,0,2\n")
    with pytest.raises(ValueError, match="line 2"):
        list(loader)
    assert len(list(CandleDataLoader(path, window_size=1))) == 1
    with pytest.raises(ValueError, match="open_time"):
        list(CandleDataLoader(path, time_column="open_time"))


def test_header_only_produces_no_batches(tmp_path):
    path, _ = prices_file(tmp_path, 0)
    assert list(CandleDataLoader(path)) == []


@pytest.mark.parametrize("text,expected", [
    ("20240229T100000", datetime(2024, 2, 29, 10)),
    ("2024-02-29T10", datetime(2024, 2, 29, 10)),
    ("2024-02-29", datetime(2024, 2, 29)),
    ("2024-02-29T10:00:00+00:00:01", datetime(2024, 2, 29, 9, 59, 59)),
    ("2024-03-01 01:30:01.123456789+0330", datetime(2024, 2, 29, 22, 0, 1, 123456)),
])
def test_native_iso_times_match_dictionary_labels(tmp_path, text, expected):
    path = tmp_path / "input.csv"
    path.write_text(f"open,high,low,close,time\n2,5,1,3,{text}")
    loader = CandleDataLoader(path, window_size=1, use_axis=True, time_column="time", width=512)
    record = dict(open=2, high=5, low=1, close=3, time=expected)
    np.testing.assert_array_equal(next(iter(loader)), render([record], 128, 512, use_axis=True))


@pytest.mark.parametrize("text", ["2024-02-30", "0000-12-31T23:59:59-05:00",
                                  "2024-01-01T00:00:60Z", "0001-01-01T00:00+01:00"])
def test_invalid_iso_time(tmp_path, text):
    path = tmp_path / "input.csv"
    path.write_text(f"open,high,low,close,time\n2,5,1,3,{text}")
    with pytest.raises(ValueError, match="line 2:"):
        list(CandleDataLoader(path, time_column="time"))


def test_stream_crosses_read_buffer_and_reports_physical_line(tmp_path):
    path = tmp_path / "input.csv"
    path.write_text('note,open,high,low,close\n"' + "x" * 70000 + '\n""end""",1e0,2,0,1.5\nbad,1,2,0,4')
    stream = CandleDataLoader(path, window_size=1, batch_size=1).iter_ohlc()
    np.testing.assert_array_equal(next(stream), [[[1, 2, 0, 1.5]]])
    with pytest.raises(ValueError, match="line 4: invalid OHLC"):
        next(stream)


def test_blank_lines_do_not_change_stride_and_gaps_are_validated(tmp_path):
    path = tmp_path / "input.csv"
    path.write_text("\nopen,high,low,close\n1,2,0,2\n\n2,3,1,3\n3,4,2,4\n")
    loader = CandleDataLoader(path, window_size=1, stride=2)
    np.testing.assert_array_equal(next(loader.iter_ohlc())[:, 0, 0], [1, 3])
    path.write_text("open,high,low,close\n1,2,0,2\n2,3,1,4\n3,4,2,4\n")
    with pytest.raises(ValueError, match="line 3: invalid OHLC"):
        list(loader)


@pytest.mark.parametrize("options,error", [
    ({"window_size": False}, TypeError), ({"batch_size": 0}, ValueError),
    ({"stride": -1}, ValueError), ({"width": 1.5}, TypeError), ({"height": 0}, ValueError),
    ({"time_column": " "}, ValueError), ({"time_column": 1}, TypeError),
    ({"use_axis": 1}, TypeError), ({"use_axis": True, "height": 63}, ValueError),
    ({"use_axis": True, "width": 111}, ValueError), ({"reuse_buffer": "no"}, TypeError),
    ({"drop_last": 1}, TypeError),
])
def test_bad_options_fail_before_io(options, error):
    with pytest.raises(error):
        CandleDataLoader("missing.csv", **options)

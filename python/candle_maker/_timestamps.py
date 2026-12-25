"""Datetime handling for dictionary inputs and the Python benchmark reference."""

from datetime import datetime, timezone


def normalize_time(value: datetime, awareness: bool | None, where: str) -> tuple[datetime, bool]:
    aware = value.utcoffset() is not None
    if awareness is not None and awareness != aware:
        raise ValueError(f"{where}: do not mix naive and timezone-aware datetimes")
    if aware:
        try:
            value = value.astimezone(timezone.utc)
        except (OverflowError, ValueError) as error:
            raise ValueError(f"{where}: time cannot be represented in UTC") from error
    return value, aware


def time_ticks(times, width):
    result = []
    for sample in times:
        if sample is None:
            result.append(None)
            continue
        microseconds = any(value.microsecond for value in sample)
        seconds = microseconds or any(value.second for value in sample)
        time_chars = 15 if microseconds else 8 if seconds else 5
        label_width = max(10, time_chars) * 6 - 1
        count = min(5, max(1, (width - 72) // (label_width + 12) + 1), len(sample))
        indices = [(len(sample) - 1) // 2] if count == 1 else [
            (len(sample) - 1) * i // (count - 1) for i in range(count)
        ]
        ticks = []
        for candle_index in indices:
            value = sample[candle_index]
            date = f"{value.year:04d}-{value.month:02d}-{value.day:02d}"
            clock = f"{value.hour:02d}:{value.minute:02d}"
            if seconds:
                clock += f":{value.second:02d}"
            if microseconds:
                clock += f".{value.microsecond:06d}"
            ticks.append((candle_index, date + "\n" + clock))
        result.append(ticks)
    return result if any(sample is not None for sample in result) else None

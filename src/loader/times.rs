use crate::axis::TimeTicks;
use chrono::{Datelike, NaiveDate, NaiveDateTime, NaiveTime, TimeDelta, Timelike};
use std::fmt::Write;

const INVALID: &str = "invalid ISO timestamp";

/// Accept extended and compact ISO clocks, including reduced precision.
fn clock(text: &str) -> Option<NaiveTime> {
    let (main, fraction) = match text.split_once(['.', ',']) {
        Some((main, fraction)) if !fraction.is_empty() => (main, fraction),
        Some(_) => return None,
        None => (text, ""),
    };
    if !main.is_ascii() {
        return None;
    }
    let (hour, minute, second) = match main.len() {
        2 => (main, "00", "00"),
        4 => (&main[..2], &main[2..], "00"),
        5 if main.as_bytes()[2] == b':' => (&main[..2], &main[3..], "00"),
        6 => (&main[..2], &main[2..4], &main[4..]),
        8 if main.as_bytes()[2] == b':' && main.as_bytes()[5] == b':' => {
            (&main[..2], &main[3..5], &main[6..])
        }
        _ => return None,
    };
    let pair = |s: &str| {
        let [a @ b'0'..=b'9', b @ b'0'..=b'9'] = *s.as_bytes() else {
            return None;
        };
        Some(u32::from(a - b'0') * 10 + u32::from(b - b'0'))
    };
    let mut micros = 0;
    for (i, b) in fraction.bytes().enumerate() {
        if !b.is_ascii_digit() {
            return None;
        }
        if i < 6 {
            micros = 10 * micros + u32::from(b - b'0');
        }
    }
    micros *= 10u32.pow(6 - fraction.len().min(6) as u32);
    NaiveTime::from_hms_micro_opt(pair(hour)?, pair(minute)?, pair(second)?, micros)
}

pub(super) fn parse(
    text: &str,
    awareness: &mut Option<bool>,
) -> Result<NaiveDateTime, &'static str> {
    let text = text.trim();
    let (length, format) = match text.as_bytes().get(4) {
        Some(b'-') => (10, "%Y-%m-%d"),
        _ => (8, "%Y%m%d"),
    };
    let (date, rest) = text.split_at_checked(length).ok_or(INVALID)?;
    let date = NaiveDate::parse_from_str(date, format).map_err(|_| INVALID)?;
    if !(1..=9999).contains(&date.year()) {
        return Err(INVALID);
    }
    let time = if rest.is_empty() {
        "00"
    } else {
        rest.strip_prefix(['T', 't', ' ']).ok_or(INVALID)?
    };
    let (time, offset) = if let Some(time) = time.strip_suffix('Z') {
        (time, Some(TimeDelta::zero()))
    } else if let Some(i) = time.find(['+', '-']) {
        let offset = clock(&time[i + 1..]).ok_or(INVALID)?;
        let delta = offset - NaiveTime::MIN;
        (
            &time[..i],
            Some(if time.as_bytes()[i] == b'+' {
                delta
            } else {
                -delta
            }),
        )
    } else {
        (time, None)
    };
    let aware = offset.is_some();
    let value = date
        .and_time(clock(time).ok_or(INVALID)?)
        .checked_sub_signed(offset.unwrap_or_default())
        .filter(|t| (1..=9999).contains(&t.year()))
        .ok_or("time cannot be represented in UTC")?;
    if awareness.is_some_and(|previous| previous != aware) {
        return Err("do not mix naive and timezone-aware datetimes");
    }
    *awareness = Some(aware);
    Ok(value)
}

/// Match the dictionary adapter's precision and tick positions per window.
pub(super) fn ticks(sample: &[NaiveDateTime], width: usize) -> TimeTicks {
    let micros = sample.iter().any(|t| t.nanosecond() >= 1000);
    let seconds = micros || sample.iter().any(|t| t.second() != 0);
    let label_width = if micros { 89 } else { 59 };
    let count = (width.saturating_sub(72) / (label_width + 12) + 1)
        .min(5)
        .min(sample.len());
    (0..count)
        .map(|i| {
            let index = if count == 1 {
                (sample.len() - 1) / 2
            } else {
                (sample.len() - 1) * i / (count - 1)
            };
            let t = sample[index];
            let mut label = String::with_capacity(26);
            write!(
                label,
                "{:04}-{:02}-{:02}\n{:02}:{:02}",
                t.year(),
                t.month(),
                t.day(),
                t.hour(),
                t.minute()
            )
            .unwrap();
            if seconds {
                write!(label, ":{:02}", t.second()).unwrap();
            }
            if micros {
                write!(label, ".{:06}", t.nanosecond() / 1000).unwrap();
            }
            (index, label)
        })
        .collect()
}

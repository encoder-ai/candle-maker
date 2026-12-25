//! Streaming, strict comma-separated records. Reuse the decoded bytes and
//! field boundaries, including for fields spanning physical lines.

use std::io::{self, BufRead, Bytes};
use std::iter::Peekable;

const MAX_FIELD_CHARS: usize = 131_072; // Match csv.reader's default.

pub(super) struct Records<R: BufRead> {
    input: Peekable<Bytes<R>>,
    pub line: usize,
    /// Logical byte position, excluding any read-ahead by BufReader or peek().
    pub offset: u64,
    bytes: Vec<u8>,
    ends: Vec<usize>,
}

pub(super) struct Record<'a> {
    text: &'a str,
    ends: &'a [usize],
    pub line: usize,
}

impl Record<'_> {
    pub fn len(&self) -> usize {
        self.ends.len() - 1
    }

    pub fn field(&self, index: usize) -> &str {
        &self.text[self.ends[index]..self.ends[index + 1] - 1]
    }
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

impl<R: BufRead> Records<R> {
    pub fn new(mut input: R) -> io::Result<Self> {
        let bom = input.fill_buf()?.starts_with(b"\xef\xbb\xbf");
        if bom {
            input.consume(3);
        }
        Ok(Self::at(input, if bom { 3 } else { 0 }, 0))
    }

    pub fn at(input: R, offset: u64, line: usize) -> Self {
        Self {
            input: input.bytes().peekable(),
            line,
            offset,
            bytes: Vec::new(),
            ends: Vec::new(),
        }
    }

    pub fn read(&mut self) -> io::Result<Option<Record<'_>>> {
        enum State {
            Start,
            Plain,
            Quoted,
            AfterQuote,
        }
        use State::*;
        self.bytes.clear();
        self.ends.clear();
        self.ends.push(0);
        let mut state = Start;
        let mut new_line = true;
        while let Some(byte) = self.input.next() {
            if new_line {
                self.line += 1;
                new_line = false;
            }
            let mut byte = byte?;
            self.offset += 1;
            if matches!(byte, b'\r' | b'\n') {
                if byte == b'\r' && matches!(self.input.peek(), Some(Ok(b'\n'))) {
                    self.input.next();
                    self.offset += 1;
                    if matches!(state, Quoted) {
                        self.bytes.push(b'\r');
                        byte = b'\n';
                    }
                }
                new_line = true;
                if !matches!(state, Quoted) {
                    if self.ends.len() == 1 && matches!(state, Start) {
                        continue; // Blank physical line.
                    }
                    break;
                }
            }

            match (&state, byte) {
                (Start | AfterQuote, b'"') => {
                    if matches!(state, AfterQuote) {
                        self.bytes.push(b'"');
                    }
                    state = Quoted;
                }
                (Quoted, b'"') => state = AfterQuote,
                (Quoted, _) => self.bytes.push(byte),
                (_, b',') => {
                    // Keep an ASCII separator so invalid UTF-8 cannot straddle fields.
                    self.bytes.push(b',');
                    self.ends.push(self.bytes.len());
                    state = Start;
                }
                (AfterQuote, _) => return Err(invalid("expected comma after closing quote")),
                _ => {
                    self.bytes.push(byte);
                    state = Plain;
                }
            }
            // Bound memory even if a damaged quote consumes the rest of the file.
            if self.bytes.len() - self.ends.last().unwrap() > 4 * MAX_FIELD_CHARS {
                return Err(invalid("CSV field too large"));
            }
        }
        if matches!(state, Quoted) {
            return Err(invalid("unterminated quoted field"));
        }
        if self.ends.len() == 1 && matches!(state, Start) {
            return Ok(None);
        }
        self.bytes.push(b',');
        self.ends.push(self.bytes.len());
        let text = std::str::from_utf8(&self.bytes).map_err(|_| invalid("invalid UTF-8"))?;
        if text.len() > MAX_FIELD_CHARS
            && self.ends.windows(2).any(|p| {
                p[1] - p[0] > MAX_FIELD_CHARS + 1
                    && text[p[0]..p[1] - 1].chars().count() > MAX_FIELD_CHARS
            })
        {
            return Err(invalid("CSV field too large"));
        }
        Ok(Some(Record {
            text,
            ends: &self.ends,
            line: self.line,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::BufReader;

    #[test]
    fn quoted_records_cross_buffers_and_count_physical_lines() {
        let input = b"\xef\xbb\xbf\r\n\"open\",extra,\r1,\"a,\r\nb\"\"c\",2\n\n3,4,5";
        let mut reader = Records::new(BufReader::with_capacity(4, &input[..])).unwrap();
        let header = reader.read().unwrap().unwrap();
        assert_eq!(
            (header.line, header.field(0), header.field(2)),
            (2, "open", "")
        );
        let row = reader.read().unwrap().unwrap();
        assert_eq!((row.line, row.field(1)), (4, "a,\r\nb\"c"));
        let row = reader.read().unwrap().unwrap();
        assert_eq!((row.line, row.field(2)), (6, "5"));
        assert!(reader.read().unwrap().is_none());
    }

    #[test]
    fn checkpoints_resume_after_cr_peek_and_multiline_utf8() {
        let input = "\u{feff}name,id\rα,1\r\n\n\"β\nγ\",2\rδ,3".as_bytes();
        let mut reader = Records::new(BufReader::with_capacity(4, input)).unwrap();
        for (name, line) in [("name", 1), ("α", 2), ("β\nγ", 5), ("δ", 6)] {
            let offset = reader.offset;
            let mut resumed = Records::at(&input[offset as usize..], offset, reader.line);
            let row = resumed.read().unwrap().unwrap();
            assert_eq!((row.field(0), row.line), (name, line));
            reader.read().unwrap().unwrap();
            assert_eq!(resumed.offset, reader.offset);
        }
        assert_eq!(reader.offset as usize, input.len());
    }

    #[test]
    fn rejects_bad_utf8_and_bad_quotes() {
        for data in [b"1,\xc2,\xa0".as_slice(), b"\"a\"x", b"\"a\nb"] {
            let mut reader = Records::new(data).unwrap();
            assert!(reader.read().is_err());
        }
    }
}

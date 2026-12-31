//! Incremental parser for `text/event-stream` bodies.

/// Collects the `data` of server-sent events from chunks of bytes. Other
/// fields (`event`, `id`, `retry`) are ignored.
#[derive(Default)]
pub(crate) struct SseDecoder {
    // Bytes, not text: a chunk can end in the middle of a character.
    buffer: Vec<u8>,
    data: Option<String>,
}

impl SseDecoder {
    pub(crate) fn push(&mut self, chunk: &[u8]) {
        self.buffer.extend_from_slice(chunk);
    }

    /// The data of the next complete event, if one has arrived.
    pub(crate) fn next_event(&mut self) -> Option<String> {
        while let Some(end) = self.buffer.iter().position(|b| *b == b'\n') {
            let line: Vec<u8> = self.buffer.drain(..=end).collect();
            let line = String::from_utf8_lossy(&line);
            let line = line.trim_end_matches(['\r', '\n']);
            if line.is_empty() {
                // A blank line ends the event.
                if let Some(data) = self.data.take() {
                    return Some(data);
                }
            } else if let Some(value) = line.strip_prefix("data:") {
                let value = value.strip_prefix(' ').unwrap_or(value);
                match &mut self.data {
                    Some(data) => {
                        data.push('\n');
                        data.push_str(value);
                    }
                    None => self.data = Some(value.to_string()),
                }
            }
        }
        None
    }

    /// The data of a last event whose closing blank line never came. Call it
    /// once the stream has ended and `next_event` returns `None`.
    pub(crate) fn finish(&mut self) -> Option<String> {
        self.push(b"\n\n");
        self.next_event()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(chunks: &[&[u8]]) -> Vec<String> {
        let mut decoder = SseDecoder::default();
        let mut events = Vec::new();
        for chunk in chunks {
            decoder.push(chunk);
            while let Some(event) = decoder.next_event() {
                events.push(event);
            }
        }
        events.extend(decoder.finish());
        events
    }

    #[test]
    fn parses_events_in_any_chunking() {
        let body = "event: x\r\ndata: {\"t\":\"héllo 🦀\"}\r\n\r\n: comment\n\ndata:a\ndata: b\n\ndata: last";
        let expected = ["{\"t\":\"héllo 🦀\"}", "a\nb", "last"];
        assert_eq!(decode(&[body.as_bytes()]), expected);
        for size in 1..12 {
            let chunks: Vec<&[u8]> = body.as_bytes().chunks(size).collect();
            assert_eq!(decode(&chunks), expected, "chunk size {size}");
        }
    }

    #[test]
    fn empty_stream_has_no_events() {
        assert!(decode(&[]).is_empty());
        assert!(decode(&[b"\n\n", b"event: ping\n\n"]).is_empty());
    }
}

//! RFC 4648 base64 encoding and decoding.

use anyhow::{Result, bail, ensure};

/// Encodes `bytes` as standard RFC 4648 base64 (`+/`) with `=` padding.
pub fn encode_base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        for (j, shift) in [18, 12, 6, 0].into_iter().enumerate() {
            out.push(if j <= chunk.len() {
                ALPHABET[((n >> shift) & 63) as usize] as char
            } else {
                '='
            });
        }
    }
    out
}

/// Decodes base64 in the standard (`+/`) or URL-safe (`-_`) alphabet, mixed
/// freely, with optional `=` padding; ASCII whitespace is skipped. Refuses
/// any other character, padding in the middle, and a final group of one
/// character (which cannot encode a byte).
pub fn decode_base64(text: &str) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3 + 2);
    let mut acc: u32 = 0;
    let mut bits = 0u32;
    let mut chars = 0usize;
    let mut padding = 0usize;
    for (at, byte) in text.bytes().enumerate() {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => {
                padding += 1;
                ensure!(
                    padding <= 2,
                    "base64 payload has more than two '=' padding characters"
                );
                continue;
            }
            b' ' | b'\t' | b'\r' | b'\n' => continue,
            _ => bail!(
                "base64 payload has an invalid character {:?} at offset {at}",
                char::from(byte)
            ),
        };
        ensure!(
            padding == 0,
            "base64 payload has data after its '=' padding (offset {at})"
        );
        acc = (acc << 6) | u32::from(value);
        bits += 6;
        chars += 1;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    let rem = chars % 4;
    ensure!(
        rem != 1,
        "base64 payload ends with a lone character: its length is not a multiple of 4"
    );
    if padding > 0 {
        ensure!(
            (rem + padding).is_multiple_of(4),
            "base64 payload has {padding} '=' padding characters for {rem} trailing characters"
        );
    }
    // The two or four bits an incomplete final group leaves over carry no
    // byte; a canonical encoder leaves them zero and a sloppy one is not
    // worth refusing over.
    Ok(out)
}

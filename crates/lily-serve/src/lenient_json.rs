//! JSON from clients that cut text by UTF-16 units.
//!
//! JavaScript's `"ok 😀".slice(0, 4)` keeps the first half of the emoji's
//! surrogate pair, and older serializers send it as a lone `\ud83d`. No Rust
//! string can hold that, so serde_json refuses the document. The text stays
//! in the client's history, so refusing it would refuse every later request
//! of the conversation too. The half becomes U+FFFD instead, as when a
//! browser encodes such a string.

use serde::de::DeserializeOwned;

/// [`serde_json::from_slice`], with the unpaired surrogate escapes of `json`
/// replaced in place when it does not parse as it is. A document that parses
/// is never scanned, and any other defect is still an error.
pub fn from_slice<T: DeserializeOwned>(json: &mut [u8]) -> serde_json::Result<T> {
    match serde_json::from_slice(json) {
        Err(_) if replace_lone_surrogates(json) => serde_json::from_slice(json),
        parsed => parsed,
    }
}

/// Overwrites every unpaired `\ud800` to `\udfff` with `\ufffd`, which is as
/// long; whether there was one.
fn replace_lone_surrogates(json: &mut [u8]) -> bool {
    let mut replaced = false;
    let mut at = 0;
    while at < json.len() {
        if json[at] != b'\\' {
            at += 1;
            continue;
        }
        match unicode_escape(&json[at..]) {
            Some(0xd800..=0xdbff)
                if matches!(unicode_escape(&json[at + 6..]), Some(0xdc00..=0xdfff)) =>
            {
                at += 12;
            }
            Some(0xd800..=0xdfff) => {
                json[at..at + 6].copy_from_slice(br"\ufffd");
                replaced = true;
                at += 6;
            }
            // Any other escape: past the escaped byte, so that the second
            // backslash of `\\ud83d` does not start one.
            _ => at += 2,
        }
    }
    replaced
}

/// The UTF-16 unit of the `\uXXXX` that `json` starts with.
fn unicode_escape(json: &[u8]) -> Option<u16> {
    let digits = json.strip_prefix(br"\u")?.get(..4)?;
    u16::from_str_radix(std::str::from_utf8(digits).ok()?, 16).ok()
}

#[cfg(test)]
#[path = "../tests/unit/serve/lenient_json.rs"]
mod tests;

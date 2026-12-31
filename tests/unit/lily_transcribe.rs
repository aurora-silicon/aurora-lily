//! File admission must fail before either checkpoint is opened.

use super::*;

#[test]
fn accepts_exact_limit_and_detects_a_growing_file() {
    assert_eq!(bounded_input(&b"abcd"[..], 4).unwrap(), b"abcd");
    assert_eq!(bounded_input(&b"abc"[..], 4).unwrap(), b"abc");
    let mut growing = io::Cursor::new(b"abcdef");
    assert!(bounded_input(&mut growing, 4).is_err());
    assert_eq!(growing.position(), 5);
    assert!(bounded_input(io::repeat(0), 4).is_err());
}

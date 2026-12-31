use super::*;

#[test]
fn bpe_bytes_round_trip_even_across_codepoint_boundaries() {
    let mut next = 256;
    let alphabet: String = (0..256)
        .map(|n| {
            let c = match n {
                33..=126 | 161..=172 | 174..=255 => n,
                _ => {
                    next += 1;
                    next - 1
                }
            };
            char::from_u32(c).unwrap()
        })
        .collect();
    assert_eq!(piece_bytes(&alphabet).unwrap(), (0..=255).collect::<Vec<u8>>());
    assert_eq!(piece_bytes("ĠhelloĊ").unwrap(), b" hello\n");
}

#[test]
fn prompt_splices_contiguous_audio_before_suffix_and_reserves_one_slot() {
    let p = Prompt::new(vec![8, 4], &[6, 9], 3, 10, 100).unwrap();
    assert_eq!(p.tokens, [8, 4, 0, 0, 0, 6, 9]);
    assert_eq!(p.audio.start, 2);
    assert_eq!(p.audio.end(), 5);
    assert!(!p.audio.non_causal);
    assert_eq!(p.budget, 2);
    let e = Prompt::new(vec![8, 4], &[6, 9], 3, 8, 1).err().unwrap();
    assert!(e.is::<PolicyError>());
}

#[test]
fn commit_holds_whitespace_and_incomplete_utf8_and_propagates_disconnect() {
    let mut output = Output::default();
    let mut deltas = Vec::new();
    for piece in [&b" \n"[..], b"hi ", b"\xe2", b"\x82\xac ", b"\xff", b"\xe2\x82"] {
        output
            .commit(1, piece, &mut |s| {
                deltas.push(s.to_string());
                Ok(())
            })
            .unwrap();
    }
    assert_eq!(deltas, ["hi", " €", " �"]);
    assert_eq!(output.text, "hi € �");
    assert!(output.nonblank);
    assert!(output.commit(2, b"x", &mut |_| anyhow::bail!("disconnected")).is_err());
}

#[test]
fn runaway_keeps_the_triggering_token() {
    let mut output = Output::default();
    for i in 0..36 {
        assert_eq!(output.commit(2, b"a", &mut |_| Ok(())).unwrap(), i == 35);
    }
    assert_eq!(output.text, "a".repeat(36));
}

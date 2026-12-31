//! SentencePiece port against libsentencepiece: a hand-built BPE model checks
//! the parser, the merge order, user-defined symbols and the decode rules
//! without a checkpoint; with the encoder GGUF, every string of
//! `tests/goldens/nemotron_transcribe/spm_golden.jsonl` (recorded with the
//! reference's libsentencepiece at commit 31646a46 on the head's own model,
//! see the README there) must encode, normalize and decode identically.

use super::*;

/// Protobuf writer for the synthetic models.
fn varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}
fn field_bytes(out: &mut Vec<u8>, number: u64, bytes: &[u8]) {
    varint(out, number << 3 | 2);
    varint(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}
fn field_varint(out: &mut Vec<u8>, number: u64, v: u64) {
    varint(out, number << 3);
    varint(out, v);
}

/// A BPE model of `pieces` (piece, score, type) without a charsmap.
fn model(pieces: &[(&str, f32, u64)], add_dummy_prefix: bool) -> Vec<u8> {
    let mut proto = Vec::new();
    for (piece, score, kind) in pieces {
        let mut p = Vec::new();
        field_bytes(&mut p, 1, piece.as_bytes());
        varint(&mut p, 2 << 3 | 5);
        p.extend_from_slice(&score.to_le_bytes());
        field_varint(&mut p, 3, *kind);
        field_bytes(&mut proto, 1, &p);
    }
    let mut trainer = Vec::new();
    field_varint(&mut trainer, 3, 2);
    field_bytes(&mut proto, 2, &trainer);
    let mut normalizer = Vec::new();
    field_bytes(&mut normalizer, 1, b"identity");
    field_varint(&mut normalizer, 3, u64::from(add_dummy_prefix));
    field_varint(&mut normalizer, 4, 0);
    field_bytes(&mut proto, 3, &normalizer);
    proto
}

fn toy() -> SentencePiece {
    SentencePiece::from_proto(&model(
        &[
            ("<unk>", 0.0, 2),
            ("<s>", 0.0, 3),
            ("<tag>", 0.0, 4),
            ("▁", -1.0, 1),
            ("a", -2.0, 1),
            ("b", -2.0, 1),
            ("c", -2.0, 1),
            ("ab", -0.5, 1),
            ("bc", -0.5, 1),
            ("▁ab", -0.2, 1),
            ("abc", -0.1, 1),
            ("cc", -3.0, 5),
            ("ccc", -0.05, 1),
        ],
        true,
    ))
    .expect("toy model")
}

#[test]
fn toy_bpe_merges_ties_and_user_symbols() {
    let sp = toy();
    // "▁abc": ab and bc tie at -0.5 and the leftmost wins; then abc (-0.1)
    // beats ▁ab (-0.2), and ▁abc is no piece.
    assert_eq!(sp.encode_pieces("abc"), ["▁", "abc"]);
    assert_eq!(sp.encode("abc"), [3, 10]);
    // Without the c, ▁ab follows ab.
    assert_eq!(sp.encode_pieces("ab"), ["▁ab"]);
    // A user-defined symbol is atomic, in the middle of a word too.
    assert_eq!(sp.encode_pieces("a<tag>b"), ["▁", "a", "<tag>", "b"]);
    // Unknown characters merge into one unknown piece.
    assert_eq!(sp.encode("xyz a"), [3, 0, 3, 4]);
    // The unused piece "cc" resegments into c c; "ccc" merges through it.
    assert_eq!(sp.encode_pieces(" cc"), ["▁", "▁", "c", "c"]);
    assert_eq!(sp.encode(" cc"), [3, 3, 6, 6]);
    assert_eq!(sp.encode_pieces("ccc"), ["▁", "ccc"]);
    assert!(sp.encode("").is_empty());
}

#[test]
fn toy_normalize_decode_and_lookup() {
    let sp = toy();
    // remove_extra_whitespaces = false keeps every space.
    assert_eq!(sp.normalize("  a  b "), "▁▁▁a▁▁b▁");
    assert_eq!(sp.normalize(""), "");
    assert_eq!(sp.piece_to_id("<s>"), 1);
    assert_eq!(sp.piece_to_id("nope"), sp.unk_id());
    assert_eq!(sp.id_to_piece(9), Some("▁ab"));
    assert_eq!(sp.id_to_piece(99), None);
    // The first ▁ is the dummy prefix; <unk> decodes to its surface, a
    // control piece to nothing.
    assert_eq!(sp.decode(&[9, 6, 3, 4]).unwrap(), "abc a");
    assert_eq!(sp.decode(&[0, 1, 3, 4]).unwrap(), " ⁇  a");
    assert!(sp.decode(&[100]).is_err());
    // Only the first leading ▁ goes.
    assert_eq!(sp.decode(&[3, 3, 4]).unwrap(), " a");
}

#[test]
fn rejects_other_model_types() {
    let mut proto = model(&[("<unk>", 0.0, 2)], true);
    // A second trainer spec with model_type = 1 (unigram) overrides the first.
    let mut trainer = Vec::new();
    field_varint(&mut trainer, 3, 1);
    field_bytes(&mut proto, 2, &trainer);
    assert!(SentencePiece::from_proto(&proto).is_err());
}

#[test]
fn base64_is_strict() {
    assert_eq!(decode_base64("aGk=").unwrap(), b"hi");
    assert_eq!(decode_base64("aGVsbG8=").unwrap(), b"hello");
    assert_eq!(decode_base64("").unwrap(), b"");
    assert!(decode_base64("aGk").is_err());
    assert!(decode_base64("aGl=").is_err()); // non-zero trailing bits
    assert!(decode_base64("a=k=").is_err());
    assert!(decode_base64("aG k").is_err());
}

fn head_tokenizer() -> Option<SentencePiece> {
    let path = std::env::var_os("LILY_NEMOTRON_ENCODER_GGUF")?;
    Some(SentencePiece::from_gguf(std::path::Path::new(&path)).expect("CTC tokenizer"))
}

#[test]
#[ignore = "requires LILY_NEMOTRON_ENCODER_GGUF"]
fn head_tokenizer_matches_libsentencepiece() {
    let sp = head_tokenizer().expect("set LILY_NEMOTRON_ENCODER_GGUF");
    assert_eq!(sp.piece_size(), 23862);
    assert_eq!(sp.normalizer_name(), "nmt_nfkc");
    let golden = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/goldens/nemotron_transcribe/spm_golden.jsonl"
    ))
    .expect("golden");
    let mut checked = 0;
    for line in golden.lines() {
        let row: serde_json::Value = serde_json::from_str(line).expect("json");
        let text = row["t"].as_str().expect("text");
        let ids: Vec<u32> = row["i"]
            .as_array()
            .expect("ids")
            .iter()
            .map(|v| v.as_u64().expect("id") as u32)
            .collect();
        let naive = if text.is_empty() {
            String::new()
        } else {
            format!("▁{}", text.replace(' ', "▁"))
        };
        let normalized =
            row.get("n").and_then(|v| v.as_str()).map_or(naive, str::to_string);
        let decoded = row.get("d").and_then(|v| v.as_str()).unwrap_or(text);
        let own = row.get("p").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        assert_eq!(sp.encode(text), ids, "encode {text:?}");
        assert_eq!(sp.normalize(text), normalized, "normalize {text:?}");
        assert_eq!(sp.decode(&ids).unwrap(), decoded, "decode {text:?}");
        assert_eq!(sp.piece_to_id(text), own, "piece_to_id {text:?}");
        checked += 1;
    }
    assert!(checked > 8000, "{checked} golden strings");
}

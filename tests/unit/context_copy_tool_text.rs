//! Copies out of tool output that quotes a file as a JSON string or with line
//! numbers. A toy lexer stands in for the tokenizer: like BPE, it glues the
//! `n` of a `\n` escape to the word after it, so ids part at each line.

use std::cell::RefCell;

use super::*;

#[derive(Default)]
struct Toy {
    words: RefCell<Vec<String>>,
    decodes: Cell<usize>,
    encodes: Cell<usize>,
    broken: bool,
}

impl Toy {
    fn ids(&self, text: &str) -> Vec<u32> {
        let class = |c: char| match c {
            ' ' => 0,
            c if c.is_alphanumeric() || c == '_' => 1,
            _ => 2,
        };
        let mut words = self.words.borrow_mut();
        let mut ids = Vec::new();
        let mut rest = text;
        while let Some(first) = rest.chars().next() {
            let same = |c: char| class(first) != 2 && class(c) == class(first);
            let len = rest.find(|c| !same(c)).unwrap_or(rest.len());
            let (word, tail) = rest.split_at(len.max(first.len_utf8()));
            let id = words.iter().position(|w| w == word).unwrap_or_else(|| {
                words.push(word.to_owned());
                words.len() - 1
            });
            ids.push(id as u32);
            rest = tail;
        }
        ids
    }
}

impl TextCodec for Toy {
    fn to_text(&self, ids: &[u32]) -> Option<String> {
        self.decodes.set(self.decodes.get() + 1);
        let words = self.words.borrow();
        (!self.broken)
            .then(|| ids.iter().map(|&id| words[id as usize].as_str()).collect())
    }

    fn to_ids(&self, text: &str) -> Option<Vec<u32>> {
        self.encodes.set(self.encodes.get() + 1);
        Some(self.ids(text))
    }
}

fn source(lines: usize) -> String {
    (0..lines)
        .map(|i| {
            format!(
                "    let v{i} = find(\"klucz\\t{i}\", 'ż')?; // zażółć 😀 {}\n",
                i * 7
            )
        })
        .collect()
}

fn numbered(code: &str, separator: &str) -> String {
    code.split_inclusive('\n')
        .enumerate()
        .map(|(i, line)| format!("{:>6}{separator}{line}", i + 1))
        .collect()
}

fn json(text: &str) -> String {
    serde_json::json!({ "output": text }).to_string()
}

/// `json` as Python writes it by default.
fn ascii_json(text: &str) -> String {
    let mut out = String::new();
    for c in json(text).chars() {
        if c.is_ascii() {
            out.push(c);
        } else {
            for unit in c.encode_utf16(&mut [0; 2]) {
                out.push_str(&format!("\\u{unit:04x}"));
            }
        }
    }
    out
}

fn index() -> ContextCopy {
    let mut copy = ContextCopy::with_wide_window(true, true);
    copy.unescape = true;
    copy.max_copy_cap = CONTEXT_COPY_WIDE_MAX;
    copy
}

/// Writes `reply` the way the decode loop does. Returns how many steps that
/// took and all proposals.
fn write(
    copy: &mut ContextCopy,
    reply: &[u32],
    codec: Option<&Toy>,
) -> (usize, Vec<Vec<u32>>) {
    copy.ingest(&reply[..1]);
    let (mut at, mut steps, mut proposals) = (1, 0, Vec::new());
    while at < reply.len() {
        let drafts = copy
            .propose_suffix(CONTEXT_COPY_WIDE_MAX)
            .map_or(Vec::new(), |(ids, _)| ids);
        let left = &reply[at..];
        let accepted = drafts.iter().zip(left).take_while(|(a, b)| a == b).count();
        let kept = (accepted + 1).min(left.len());
        copy.ingest(&left[..kept]);
        if let Some(codec) = codec {
            copy.index_tool_text(codec);
        }
        copy.note_outcome_clamped(
            !drafts.is_empty(),
            drafts.len(),
            accepted,
            0.0,
            accepted == left.len(),
        );
        at += kept;
        steps += 1;
        proposals.push(drafts);
    }
    (steps, proposals)
}

/// Steps to write `code` after a prompt that quotes it as `quoted`, with
/// exact matches only and with the normalized index.
fn steps(quoted: &str, code: &str) -> (usize, usize) {
    let toy = Toy::default();
    let prompt = toy.ids(&format!("<tool>{quoted}</tool>\nassistant:\n"));
    let reply = toy.ids(code);
    let run = |codec| {
        let mut copy = index();
        copy.ingest(&prompt);
        write(&mut copy, &reply, codec).0
    };
    (run(None), run(Some(&toy)))
}

#[test]
fn quoted_files_are_copied_across_their_lines() {
    let code = source(60);
    for (name, quoted) in [
        ("json", json(&code)),
        ("ascii json", ascii_json(&code)),
        ("cat -n", numbered(&code, "\t")),
        ("arrow", numbered(&code, "→")),
        ("colon", numbered(&code, ": ")),
        ("pipe", numbered(&code, " | ")),
        ("tight pipe", numbered(&code, "|")),
        ("cat -n in json", json(&numbered(&code, "\t"))),
        ("cat -n in ascii json", ascii_json(&numbered(&code, "\t"))),
    ] {
        let (exact, plain) = steps(&quoted, &code);
        assert!(plain * 3 < exact, "{name}: {plain} steps against {exact}");
    }
}

#[test]
fn a_copy_starts_where_exact_matching_finds_nothing() {
    let toy = Toy::default();
    let code = "alpha(1, 2);\nbeta(3, 4);\ngamma(5, 6);\ndelta(7, 8);\n";
    let mut copy = index();
    copy.ingest(&toy.ids(&json(code)));
    // Eight tokens or more of the first line ask for the block.
    let (start, rest) = code.split_at(code.find("gamma").unwrap());
    let first_line = start.find('\n').unwrap();
    copy.ingest(&toy.ids(&start[..first_line]));
    assert_eq!(copy.propose_suffix(MAX_COPY), None);
    copy.ingest(&toy.ids(&start[first_line..]));
    assert_eq!(copy.propose_suffix(MAX_COPY), None);
    copy.index_tool_text(&toy);
    let (drafts, len) = copy.propose_suffix(MAX_COPY).unwrap();
    assert_eq!(drafts, toy.ids(rest)[..NARROW_COPY]);
    assert!(len > SUFFIX_ENTER_MATCH);
}

#[test]
fn a_prompt_without_quoted_text_costs_one_decode_and_changes_nothing() {
    let toy = Toy::default();
    let code = "    let total = add(first, second);\n    print(total, \"done\");\n";
    let prompt = toy.ids(&format!("{code}{code}rename it\n"));
    let reply = toy.ids(&code.replace("total", "sum"));
    let (mut with, mut without) = (index(), index());
    with.ingest(&prompt);
    without.ingest(&prompt);
    assert_eq!(write(&mut with, &reply, Some(&toy)), write(&mut without, &reply, None));
    assert_eq!((toy.decodes.get(), toy.encodes.get()), (1, 0));
    assert!(with.text.is_empty());
}

#[test]
fn nothing_is_decoded_without_a_match_or_when_switched_off() {
    let toy = Toy::default();
    let code = source(20);
    let prompt = toy.ids(&json(&code));
    let mut copy = index();
    copy.ingest(&prompt);
    write(
        &mut copy,
        &toy.ids("an answer in words that quotes no code at all"),
        Some(&toy),
    );
    assert_eq!(toy.decodes.get(), 0);

    let mut off = index();
    off.unescape = false;
    off.ingest(&prompt);
    write(&mut off, &toy.ids(&code), Some(&toy));
    assert_eq!(toy.decodes.get(), 0);
}

#[test]
fn a_block_that_fails_to_decode_is_not_tried_again() {
    let toy = Toy { broken: true, ..Toy::default() };
    let code = source(20);
    let mut copy = index();
    copy.ingest(&toy.ids(&json(&code)));
    write(&mut copy, &toy.ids(&code), Some(&toy));
    assert_eq!((toy.decodes.get(), toy.encodes.get()), (1, 0));
}

#[test]
fn only_the_blocks_in_use_are_decoded_and_a_file_may_span_two() {
    let toy = Toy::default();
    let code = source(120);
    let quoted = toy.ids(&json(&code));
    // The file begins in the second block and ends in the third.
    let mut prompt = toy.ids("word, ").repeat(TEXT_BLOCK);
    prompt.truncate(2 * TEXT_BLOCK - quoted.len() / 2);
    prompt.extend_from_slice(&quoted);
    prompt.extend(toy.ids("other. ").repeat(TEXT_BLOCK));
    let mut copy = index();
    copy.ingest(&prompt);
    let (steps, _) = write(&mut copy, &toy.ids(&code), Some(&toy));
    assert!(steps < 120, "{steps} steps for 120 lines");
    assert_eq!((toy.decodes.get(), toy.encodes.get()), (2, 2));
}

#[test]
fn a_history_rebuild_forgets_the_normalized_text() {
    let toy = Toy::default();
    let code = source(20);
    let (prompt, reply) = (toy.ids(&json(&code)), toy.ids(&code));
    let mut copy = index();
    copy.ingest(&prompt);
    write(&mut copy, &reply, Some(&toy));
    assert!(!copy.text.is_empty());
    let filler = toy.ids("word, ").repeat(MAX_HISTORY / 3);
    while copy.history.len() + filler.len() <= 2 * MAX_HISTORY {
        copy.ingest(&filler);
    }
    copy.ingest(&filler);
    assert!(copy.text.is_empty() && copy.text_buckets.is_empty());
    // The prompt is gone, so its old positions must not be decoded.
    let decodes = toy.decodes.get();
    write(&mut copy, &reply, Some(&toy));
    assert_eq!(toy.decodes.get(), decodes);
}

#[test]
fn json_escapes_are_undone_once() {
    for (escaped, plain) in [
        (r#"a\nb\tc\rd"#, "a\nb\tc\rd"),
        (r#"say \"hi\" \/ C:\\new"#, r#"say "hi" / C:\new"#),
        (r"\b\f", "\u{8}\u{c}"),
        (r"za\u017c\u00F3\u0142\u0107 \ud83d\ude00!", "zażółć 😀!"),
        // A quoted escape keeps its own backslash.
        (r#"print(\"a\\n\")\n"#, "print(\"a\\n\")\n"),
        (r"ż\nó", "ż\nó"),
    ] {
        assert_eq!(unescape_json(escaped), plain, "{escaped}");
    }
}

#[test]
fn malformed_escapes_stay_as_they_are() {
    for text in [
        r"\",
        r"end\",
        r"\x41 \d+ \ż \😀",
        r"\u",
        r"\u12",
        r"\u12g4",
        r"\u+123",
        r"\u00ż",
        r"\u123ż",
        r"\ud83d",
        r"\ud83d and more",
        r"\ud83d\u0041",
        r"\ud83d\ude0",
        r"\ud83dżżż",
        r"\ude00",
    ] {
        // `\u0041` alone is a good escape; the lone surrogate before it is not.
        let want = text.replace(r"\u0041", "A");
        assert_eq!(unescape_json(text), want, "{text}");
    }
    assert_eq!(unescape_json(r"\\\"), r"\\");
}

#[test]
fn line_numbers_go_and_other_digits_stay() {
    for (line, code) in [
        ("     1\tfn main() {\n", "fn main() {\n"),
        ("12→\tx\n", "\tx\n"),
        ("123: let ż = 1;\n", "let ż = 1;\n"),
        ("123 |     x\n", "    x\n"),
        ("123|x", "x"),
        ("7\t\n", "\n"),
        ("7:\n", "\n"),
        ("7 |\r\n", "\r\n"),
    ] {
        assert_eq!(strip_line_number(line), Some(code), "{line:?}");
    }
    for line in [
        "",
        "\n",
        "x = 1\n",
        "42\n",
        "42",
        "12:30\n",
        "3.14: pi\n",
        "12345678: x\n",
        "٣: x\n",
        "\t1\tx\n",
    ] {
        assert_eq!(strip_line_number(line), None, "{line:?}");
    }
}

#[test]
fn escapes_in_the_code_of_a_numbered_line_are_kept() {
    assert_eq!(
        plain_tool_text("  1\tprint(\"a\\n\")\n  2\tdone\n").as_deref(),
        Some("print(\"a\\n\")\ndone\n")
    );
    assert_eq!(
        plain_tool_text(r#"{"output": "1\tprint(\"a\\n\")\n2\tdone\n"}"#).as_deref(),
        Some("{\"output\": \"1\tprint(\"a\\n\")\ndone\n\"}")
    );
    assert_eq!(plain_tool_text("fn main() {}\n"), None);
    assert_eq!(plain_tool_text(r"a regex \d+\."), None);
}

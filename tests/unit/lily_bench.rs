use super::*;

fn parse_cli(extra: &[&str]) -> Cli {
    let mut args = vec![
        "lily-bench",
        "--model",
        "/tmp/model",
        "--prompt-len",
        "1024",
        "--json-out",
        "/tmp/out.json",
    ];
    args.extend_from_slice(extra);
    let mut cli = Cli::try_parse_from(args).expect("valid lily-bench CLI arguments");
    resolve_drafts(&mut cli).expect("valid draft count");
    cli
}

#[test]
fn metadata_describes_the_measured_prompt_and_preserves_mode_fields() {
    let mut report = serde_json::json!({"workload": {"decode_steps": 32}});
    let cli = parse_cli(&["--prompt-text", "code.txt", "--warmup-text", "warm.txt"]);
    add_metadata(&mut report, &cli, "qwen4-35b-a3b");
    assert_eq!(report["meta"]["model_id"], "qwen4-35b-a3b");
    assert_eq!(
        report["meta"]["source_id"],
        option_env!("LILY_BENCH_SOURCE_ID").unwrap_or("unknown")
    );
    assert_eq!(report["workload"]["prompt"], "code.txt");
    assert_eq!(report["workload"]["prompt_kind"], "text_file");
    assert_eq!(report["workload"]["prompt_len"], 1024);
    assert_eq!(report["workload"]["decode_steps"], 32);

    let mut tail = serde_json::json!({"tail_tokens": 8});
    add_metadata(&mut tail, &parse_cli(&["--warmup-text", "warm.txt"]), "test");
    assert_eq!(tail["tail_tokens"], 8);
    assert_eq!(tail["workload"]["prompt"], "synthetic");
    assert_eq!(tail["workload"]["prompt_kind"], "u32_golden_ratio_hash_mod_vocab");
}

/// A fitted load holds back room for every session snapshot it is told to
/// expect. The bench takes none in any mode, so it must ask for none.
#[test]
fn every_mode_loads_without_room_for_session_snapshots() {
    let modes: [(&[&str], usize); 6] = [
        (&["--drafts", "0"], 0),
        (&["--drafts", "5"], 5),
        (&["--drafts", "5", "--dflash2", "/tmp/drafter"], 5),
        (&["--drafts", "0", "--batch-rows", "4"], 0),
        (&["--drafts", "0", "--batch-rows", "4", "--no-park"], 0),
        (&["--drafts", "0", "--tail-len", "256"], 0),
    ];
    for (mode, drafts) in modes {
        let mut args = vec!["--memory-limit-gb", "10"];
        args.extend_from_slice(mode);
        let options = load_options(&parse_cli(&args)).expect("load options");
        assert_eq!(options.mtp_drafts, drafts, "{mode:?}");
        assert_eq!(options.dflash2.is_some(), mode.contains(&"--dflash2"), "{mode:?}");
        assert_eq!(options.session_checkpoints, Some(0), "{mode:?}");
    }
}

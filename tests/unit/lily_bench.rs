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
    Cli::try_parse_from(args).expect("valid lily-bench CLI arguments")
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

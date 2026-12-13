// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

//! Prefill performance comparison: infer_train vs reference
//!
//! Usage:
//!   cargo run --release --bin prefill_perf_compare -- -m <model.gguf>
//!
//! Default: pp512, tg128, 8 threads, compare with reference

use clap::Parser;
use infer_train::inference::{ForwardExecutor, SimpleModel};
use infer_train::model::GGUFFile;
use infer_train::tokenizer::create_tokenizer;
use std::process::Command;
use std::time::Instant;

#[derive(Parser)]
#[command(name = "prefill_perf_compare")]
struct Args {
    /// Model path (GGUF file)
    #[arg(short, long)]
    model: String,

    /// Number of prompt tokens (prefill)
    #[arg(short = 'p', long, default_value = "512")]
    pp: usize,

    /// Number of tokens to generate (decode)
    #[arg(short = 'n', long, default_value = "128")]
    tg: usize,

    /// Number of threads
    #[arg(short, long, default_value = "8")]
    threads: usize,

    /// Number of iterations
    #[arg(short, long, default_value = "3")]
    iters: usize,

    /// Path to llama-cli (default: reference build dir)
    #[arg(long)]
    llama_cli: Option<String>,
}

fn main() {
    let args = Args::parse();

    let llama_cli = args.llama_cli.clone().unwrap_or_else(|| {
        format!(
            "{}/reference-official/build/bin/llama-cli",
            std::env::current_dir().unwrap().display()
        )
    });

    println!("=== Prefill Performance Comparison ===");
    println!("Model: {}", args.model);
    println!(
        "PP: {}, TG: {}, Threads: {}, Iters: {}",
        args.pp, args.tg, args.threads, args.iters
    );
    println!();

    // Warmup
    println!("=== Warmup ===");
    for i in 0..2 {
        println!("Warmup {} (ours)...", i + 1);
        let _ = run_ours(&args.model, args.pp, args.tg, args.threads);
    }
    for i in 0..2 {
        println!("Warmup {} (reference)...", i + 1);
        let _ = run_reference(
            &llama_cli,
            &args.model,
            args.pp,
            args.tg,
            args.threads,
        );
    }
    println!();

    // Measurement
    println!("=== Measurement ===");
    let mut ours_pp_times = Vec::new();
    let mut ours_tg_times = Vec::new();
    let mut llama_pp_times = Vec::new();
    let mut llama_tg_times = Vec::new();

    for i in 0..args.iters {
        println!("Iteration {}/{}", i + 1, args.iters);

        // Ours
        let (pp_time, tg_time) =
            run_ours(&args.model, args.pp, args.tg, args.threads);
        ours_pp_times.push(pp_time);
        ours_tg_times.push(tg_time);

        // reference
        let (pp_time, tg_time) = run_reference(
            &llama_cli,
            &args.model,
            args.pp,
            args.tg,
            args.threads,
        );
        llama_pp_times.push(pp_time);
        llama_tg_times.push(tg_time);
    }

    // Results
    let ours_pp_avg =
        ours_pp_times.iter().sum::<f64>() / ours_pp_times.len() as f64;
    let ours_tg_avg =
        ours_tg_times.iter().sum::<f64>() / ours_tg_times.len() as f64;
    let llama_pp_avg =
        llama_pp_times.iter().sum::<f64>() / llama_pp_times.len() as f64;
    let llama_tg_avg =
        llama_tg_times.iter().sum::<f64>() / llama_tg_times.len() as f64;

    let ours_pp_tps = args.pp as f64 / (ours_pp_avg / 1000.0);
    let ours_tg_tps = args.tg as f64 / (ours_tg_avg / 1000.0);
    let llama_pp_tps = args.pp as f64 / (llama_pp_avg / 1000.0);
    let llama_tg_tps = args.tg as f64 / (llama_tg_avg / 1000.0);

    println!();
    println!("| Backend | PP Time (ms) | PP t/s | TG Time (ms) | TG t/s |");
    println!("|---------|-------------|--------|-------------|--------|");
    println!(
        "| infer_train | {:.1} | {:.1} | {:.1} | {:.1} |",
        ours_pp_avg, ours_pp_tps, ours_tg_avg, ours_tg_tps
    );
    println!(
        "| reference | {:.1} | {:.1} | {:.1} | {:.1} |",
        llama_pp_avg, llama_pp_tps, llama_tg_avg, llama_tg_tps
    );
    println!();
    println!(
        "| Ratio | {:.2}x | {:.2}x |",
        ours_pp_tps / llama_pp_tps,
        ours_tg_tps / llama_tg_tps
    );
}

fn run_ours(
    model_path: &str,
    pp: usize,
    tg: usize,
    threads: usize,
) -> (f64, f64) {
    let gguf = GGUFFile::load(model_path).expect("Failed to load GGUF");
    let tokenizer = create_tokenizer(
        gguf.tokenizer_metadata().expect("Failed to get tokenizer metadata"),
    )
    .expect("Failed to create tokenizer");
    let model =
        SimpleModel::load(model_path, tokenizer).expect("Failed to load model");

    let mut executor =
        ForwardExecutor::new_with_threads(model, threads, threads);

    // Create dummy prompt tokens
    let prompt_tokens: Vec<u32> = (0..pp).map(|_| 1).collect();

    // Prefill
    let pp_start = Instant::now();
    if pp > 1 {
        executor.forward_batch(&prompt_tokens).expect("Forward batch failed");
    } else {
        executor.forward(prompt_tokens[0]).expect("Forward failed");
    }
    let pp_time = pp_start.elapsed().as_millis() as f64;

    // Decode
    let tg_start = Instant::now();
    let mut last_token = *prompt_tokens.last().unwrap();
    for _ in 0..tg {
        let _ = executor.forward(last_token).expect("Forward failed");
        last_token = 1; // Use fixed token
    }
    let tg_time = tg_start.elapsed().as_millis() as f64;

    (pp_time, tg_time)
}

fn run_reference(
    llama_cli: &str,
    model_path: &str,
    pp: usize,
    tg: usize,
    threads: usize,
) -> (f64, f64) {
    // Create prompt file with exact number of tokens
    // Use a simple repeated word to approximate token count
    let prompt = "Hello ".repeat(pp / 2); // Approximate token count
    let prompt_file = "/tmp/prefill_perf_prompt.txt";
    std::fs::write(prompt_file, &prompt).expect("Failed to write prompt file");

    let model_path_abs = std::fs::canonicalize(model_path)
        .expect("Failed to get absolute path")
        .to_string_lossy()
        .to_string();

    let llama_cli_dir = std::path::Path::new(llama_cli)
        .parent()
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_default();

    let output_file = "/tmp/llama_cli_output.txt";

    let output = Command::new("sh")
        .arg("-c")
        .arg(format!(
            "DYLD_LIBRARY_PATH='{}' '{}' -m '{}' -f '{}' -n {} --temp 0 --threads {} --reasoning off --single-turn --device none 2>&1 | tee {}",
            llama_cli_dir,
            llama_cli,
            model_path_abs,
            prompt_file,
            tg,
            threads,
            output_file
        ))
        .output()
        .expect("Failed to run llama-cli");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let combined = format!("{}\n{}", stdout, stderr);

    // Also read from the tee file
    let file_content = std::fs::read_to_string(output_file).unwrap_or_default();
    let combined =
        if !file_content.is_empty() { file_content } else { combined };

    // Debug: print llama-cli output
    eprintln!(
        "llama-cli stdout (first 500 chars): {}",
        &stdout.chars().take(500).collect::<String>()
    );
    eprintln!(
        "llama-cli stderr (first 500 chars): {}",
        &stderr.chars().take(500).collect::<String>()
    );
    eprintln!("llama-cli exit status: {:?}", output.status);

    // Parse output
    let mut pp_tps = 0.0f64;
    let mut tg_tps = 0.0f64;

    for line in combined.lines() {
        // New format: "[ Prompt: X t/s | Generation: Y t/s ]"
        if line.trim().starts_with('[')
            && line.contains("Prompt:")
            && line.contains("Generation:")
        {
            if let Some(pos) = line.find("Prompt:") {
                let after = &line[pos + 7..];
                if let Some(end) = after.find("t/s") {
                    if let Ok(n) = after[..end].trim().parse::<f64>() {
                        pp_tps = n;
                    }
                }
            }
            if let Some(pos) = line.find("Generation:") {
                let after = &line[pos + 11..];
                if let Some(end) = after.find("t/s") {
                    if let Ok(n) = after[..end].trim().parse::<f64>() {
                        tg_tps = n;
                    }
                }
            }
        }
    }

    // Calculate times from t/s
    let pp_time = if pp_tps > 0.0 { pp as f64 / pp_tps * 1000.0 } else { 0.0 };
    let tg_time = if tg_tps > 0.0 { tg as f64 / tg_tps * 1000.0 } else { 0.0 };

    (pp_time, tg_time)
}

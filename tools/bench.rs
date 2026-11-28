// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

//! Performance benchmark tool
//!
//! Usage:
//!   infer-train-bench -m <model.gguf> -p 512 -n 128

use clap::Parser;
use infer_train::inference::{ForwardExecutor, SimpleModel};
use infer_train::model::GgufFile;
use infer_train::tokenizer::create_tokenizer;
use std::time::Instant;

/// LLM inference benchmark tool
#[derive(Parser, Debug)]
#[command(name = "infer-train-bench")]
#[command(author, version, about)]
struct Args {
    /// Model path (GGUF file)
    #[arg(short = 'm', long)]
    model: String,

    /// Number of prompt tokens to process (prefill)
    #[arg(short = 'p', long, default_value = "512")]
    n_prompt: usize,

    /// Number of tokens to generate (decode)
    #[arg(short = 'n', long, default_value = "128")]
    n_gen: usize,

    /// Number of repetitions for each test
    #[arg(short, long, default_value = "5")]
    reps: usize,

    /// Number of threads (0 = auto)
    #[arg(short, long, default_value = "0")]
    threads: usize,
}

fn main() {
    let args = Args::parse();

    println!("| model | backend | threads | test | t/s |");
    println!("|-------|---------|---------|------|-----|");

    // Load model once
    let gguf = GgufFile::load(&args.model).expect("Failed to load GGUF");
    let meta =
        gguf.tokenizer_metadata().expect("Failed to get tokenizer metadata");
    let tokenizer = create_tokenizer(meta).expect("Failed to create tokenizer");
    let model = SimpleModel::load(&args.model, tokenizer)
        .expect("Failed to load model");
    let model_name = gguf
        .kv
        .get("general.name")
        .map(|v| format!("{:?}", v))
        .unwrap_or_else(|| "unknown".to_string());

    // Create executor once (warmup included)
    let mut executor =
        ForwardExecutor::new_with_threads(model, args.threads, args.threads);

    // Enable timing for performance analysis
    executor.enable_timing();

    // Warmup
    let prompt_tokens: Vec<u32> = (0..args.n_prompt).map(|_| 1).collect();
    if args.n_prompt > 1 {
        let _ = executor.forward_batch(&prompt_tokens);
    } else {
        let _ = executor.forward(1);
    }
    for _ in 0..args.n_gen.min(10) {
        let _ = executor.forward(1);
    }

    // Reset executor state for measurement
    executor.reset();

    // Measurement
    let mut pp_times = Vec::new();
    let mut tg_times = Vec::new();

    for i in 0..args.reps {
        executor.reset();
        let (pp_time, tg_time) =
            run_benchmark(&mut executor, args.n_prompt, args.n_gen);
        pp_times.push(pp_time);
        tg_times.push(tg_time);
    }

    // Calculate average
    let avg_pp = pp_times.iter().sum::<f64>() / pp_times.len() as f64;
    let avg_tg = tg_times.iter().sum::<f64>() / tg_times.len() as f64;

    let pp_tps = args.n_prompt as f64 / (avg_pp / 1000.0);
    let tg_tps = args.n_gen as f64 / (avg_tg / 1000.0);

    println!(
        "| {} | CPU | {} | pp{} | {:.2} |",
        model_name, args.threads, args.n_prompt, pp_tps
    );
    println!(
        "| {} | CPU | {} | tg{} | {:.2} |",
        model_name, args.threads, args.n_gen, tg_tps
    );

    // Print timing breakdown
    if let Some(timing) = executor.timing() {
        timing.print_summary();
    }
}

fn run_benchmark(
    executor: &mut ForwardExecutor,
    n_prompt: usize,
    n_gen: usize,
) -> (f64, f64) {
    // Create dummy prompt tokens (just use token 1 repeated)
    let prompt_tokens: Vec<u32> = (0..n_prompt).map(|_| 1).collect();

    // Prefill
    let pp_start = Instant::now();
    if n_prompt > 1 {
        executor.forward_batch(&prompt_tokens).expect("Prefill failed");
    } else {
        executor.forward(prompt_tokens[0]).expect("Prefill failed");
    }
    let pp_time = pp_start.elapsed().as_millis() as f64;

    // Decode (use fixed token for benchmarking, no sampling overhead)
    let tg_start = Instant::now();
    let mut last_token = *prompt_tokens.last().unwrap();
    for _ in 0..n_gen {
        let _ = executor.forward(last_token).expect("Forward failed");
        // Don't sample, just use a fixed token to avoid argmax overhead
        last_token = 1;
    }
    let tg_time = tg_start.elapsed().as_millis() as f64;

    (pp_time, tg_time)
}

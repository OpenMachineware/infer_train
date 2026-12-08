// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

//! Performance benchmark tool
//!
//! Usage:
//!   infer-train-bench -m <model.gguf> -p 512 -n 128
//!
//! Matches llama-bench behavior:
//! - Warmup: full prompt + 1 token generation
//! - Uses average ± stdev for results
//! - Separate pp and tg tests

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

/// Calculate average of a slice
fn avg(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.iter().sum::<f64>() / values.len() as f64
}

/// Calculate standard deviation of a slice
fn stdev(values: &[f64]) -> f64 {
    if values.len() <= 1 {
        return 0.0;
    }
    let mean = avg(values);
    let variance = values.iter().map(|x| (x - mean).powi(2)).sum::<f64>()
        / (values.len() - 1) as f64;
    variance.sqrt()
}

fn main() {
    let args = Args::parse();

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
        .and_then(|v| match v {
            infer_train::model::GgufValue::String(s) => Some(s.clone()),
            _ => None,
        })
        .unwrap_or_else(|| "unknown".to_string());

    // Get actual thread count
    let actual_threads =
        if args.threads == 0 { num_cpus::get() } else { args.threads };

    // Create executor
    let mut executor =
        ForwardExecutor::new_with_threads(model, args.threads, args.threads);
    executor.enable_timing();

    // Print header
    println!("| model | backend | threads | test | t/s |");
    println!("|-------|---------|---------|------|-----|");

    // ========== Prompt (prefill) test ==========
    if args.n_prompt > 0 {
        // Warmup: process full prompt (matches llama-bench)
        let warmup_tokens: Vec<u32> = (0..args.n_prompt).map(|_| 1).collect();
        if args.n_prompt > 1 {
            let _ = executor.forward_batch(&warmup_tokens);
        } else {
            let _ = executor.forward(1);
        }
        executor.reset();

        // Measurement
        let mut pp_times = Vec::new();
        for _ in 0..args.reps {
            executor.reset();
            let pp_time = run_prompt_test(&mut executor, args.n_prompt);
            pp_times.push(pp_time);
        }

        // Calculate average and stdev
        let avg_pp = avg(&pp_times);
        let std_pp = stdev(&pp_times);

        // t/s = tokens / (seconds)
        let pp_tps = args.n_prompt as f64 / (avg_pp / 1000.0);
        let pp_tps_std = args.n_prompt as f64 * (std_pp / 1000.0)
            / (avg_pp / 1000.0).powi(2);

        println!(
            "| {} | CPU | {} | pp{} | {:.2} ± {:.2} |",
            model_name, actual_threads, args.n_prompt, pp_tps, pp_tps_std
        );
    }

    // ========== Generation (decode) test ==========
    if args.n_gen > 0 {
        // Warmup: generate just 1 token (matches llama-bench)
        let _ = executor.forward(1);
        executor.reset();

        // Measurement
        let mut tg_times = Vec::new();
        for _ in 0..args.reps {
            executor.reset();
            let tg_time = run_gen_test(&mut executor, args.n_gen);
            tg_times.push(tg_time);
        }

        // Calculate average and stdev
        let avg_tg = avg(&tg_times);
        let std_tg = stdev(&tg_times);

        // t/s = tokens / (seconds)
        let tg_tps = args.n_gen as f64 / (avg_tg / 1000.0);
        let tg_tps_std =
            args.n_gen as f64 * (std_tg / 1000.0) / (avg_tg / 1000.0).powi(2);

        println!(
            "| {} | CPU | {} | tg{} | {:.2} ± {:.2} |",
            model_name, actual_threads, args.n_gen, tg_tps, tg_tps_std
        );
    }

    // Print timing breakdown
    if let Some(timing) = executor.timing() {
        println!();
        timing.print_summary();
    }
}

/// Run a single prompt test iteration
/// Returns time in milliseconds
fn run_prompt_test(executor: &mut ForwardExecutor, n_prompt: usize) -> f64 {
    let prompt_tokens: Vec<u32> = (0..n_prompt).map(|_| 1).collect();

    let start = Instant::now();
    if n_prompt > 1 {
        executor.forward_batch(&prompt_tokens).expect("Prefill failed");
    } else {
        executor.forward(prompt_tokens[0]).expect("Prefill failed");
    }
    start.elapsed().as_micros() as f64 / 1000.0
}

/// Run a single generation test iteration
/// Returns time in milliseconds
fn run_gen_test(executor: &mut ForwardExecutor, n_gen: usize) -> f64 {
    let start = Instant::now();
    for _ in 0..n_gen {
        let _ = executor.forward(1).expect("Forward failed");
    }
    start.elapsed().as_micros() as f64 / 1000.0
}

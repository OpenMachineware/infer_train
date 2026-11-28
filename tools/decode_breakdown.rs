// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

//! Decode breakdown analysis tool
//! Measures each component of decode and calculates bandwidth utilization

use clap::Parser;
use infer_train::inference::{ForwardExecutor, SimpleModel};
use infer_train::model::GgufFile;
use infer_train::tokenizer::create_tokenizer;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    /// Model path
    #[arg(short, long)]
    model: String,

    /// Number of decode tokens
    #[arg(long, default_value = "16")]
    decode_tokens: usize,

    /// Number of warmup iterations
    #[arg(long, default_value = "2")]
    warmup: usize,

    /// Number of measurement iterations
    #[arg(long, default_value = "3")]
    iterations: usize,

    /// Enable detailed timing
    #[arg(long)]
    detail: bool,
}

#[derive(Default)]
struct DecodeTiming {
    // Per-layer breakdown (averaged over layers)
    rms_norm_attn_us: u64,
    quant_input_us: u64,
    gemv_q_us: u64,
    gemv_k_us: u64,
    gemv_v_us: u64,
    qk_norm_us: u64,
    rope_us: u64,
    kv_update_us: u64,
    flash_attn_us: u64,
    gemv_o_us: u64,
    rms_norm_ffn_us: u64,
    quant_ffn_us: u64,
    gemv_gate_us: u64,
    gemv_up_us: u64,
    swiglu_us: u64,
    gemv_down_us: u64,

    // Totals
    total_layer_us: u64,
    total_decode_us: u64,
}

fn main() {
    let args = Args::parse();

    println!("=== Decode Breakdown Analysis ===");
    println!("Model: {}", args.model);
    println!("Decode tokens: {}", args.decode_tokens);
    println!();

    // Load model
    println!("Loading model...");
    let gguf = GgufFile::load(&args.model).expect("Failed to load model");
    let tokenizer = create_tokenizer(
        gguf.tokenizer_metadata().expect("Failed to get metadata"),
    )
    .expect("Failed to create tokenizer");
    let model = SimpleModel::load(&args.model, tokenizer)
        .expect("Failed to load model");

    let config = model.config().clone();
    println!("\nModel config:");
    println!("  Layers: {}", config.n_layers);
    println!("  Hidden size: {}", config.hidden_size);
    println!("  Intermediate size: {}", config.intermediate_size);
    println!("  Heads: {}", config.n_heads);
    println!("  KV heads: {}", config.n_kv_heads);

    let mut executor = ForwardExecutor::new(model);
    executor.enable_timing();

    // Create a separate tokenizer for encoding
    let gguf2 = GgufFile::load(&args.model).expect("Failed to load model");
    let tokenizer2 = create_tokenizer(
        gguf2.tokenizer_metadata().expect("Failed to get metadata"),
    )
    .expect("Failed to create tokenizer");

    // Tokenize prompt
    let tokens = tokenizer2
        .encode("Hello, how are you today?")
        .expect("Failed to tokenize");
    println!("\nPrompt tokens: {}", tokens.len());

    // Warmup
    println!("\nWarmup...");
    for _ in 0..args.warmup {
        let gguf_w = GgufFile::load(&args.model).expect("Failed to load model");
        let tok_w = create_tokenizer(
            gguf_w.tokenizer_metadata().expect("Failed to get metadata"),
        )
        .expect("Failed to create tokenizer");
        let mut exec = ForwardExecutor::new(
            SimpleModel::load(&args.model, tok_w)
                .expect("Failed to load model"),
        );
        exec.forward_batch(&tokens).expect("Forward batch failed");
        for _ in 0..4 {
            exec.forward(0).expect("Forward failed");
        }
    }

    // Measurement
    println!("\nMeasurement...");
    let mut timings: Vec<DecodeTiming> = Vec::new();

    for iter in 0..args.iterations {
        let gguf_m = GgufFile::load(&args.model).expect("Failed to load model");
        let tok_m = create_tokenizer(
            gguf_m.tokenizer_metadata().expect("Failed to get metadata"),
        )
        .expect("Failed to create tokenizer");
        let mut exec = ForwardExecutor::new(
            SimpleModel::load(&args.model, tok_m)
                .expect("Failed to load model"),
        );
        exec.enable_timing();

        // Prefill
        exec.forward_batch(&tokens).expect("Forward batch failed");

        // Decode
        let decode_start = Instant::now();
        let mut last_token = *tokens.last().unwrap();
        for _ in 0..args.decode_tokens {
            let logits = exec.forward(last_token).expect("Forward failed");
            let max_idx = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i)
                .unwrap();
            last_token = max_idx as u32;
        }
        let decode_time = decode_start.elapsed();

        // Collect timing
        let timing_stats = exec.timing();
        let mut timing = DecodeTiming::default();
        timing.total_decode_us = decode_time.as_micros() as u64;

        if let Some(stats) = timing_stats {
            // Per-layer timing (averaged)
            timing.rms_norm_attn_us =
                avg_us(&stats, "rms_norm_attn") / config.n_layers as u64;
            timing.quant_input_us =
                avg_us(&stats, "quantize_attn") / config.n_layers as u64;
            timing.gemv_q_us =
                avg_us(&stats, "gemv_q") / config.n_layers as u64;
            timing.gemv_k_us =
                avg_us(&stats, "gemv_k") / config.n_layers as u64;
            timing.gemv_v_us =
                avg_us(&stats, "gemv_v") / config.n_layers as u64;
            timing.qk_norm_us =
                avg_us(&stats, "qk_norm") / config.n_layers as u64;
            timing.rope_us = avg_us(&stats, "rope") / config.n_layers as u64;
            timing.kv_update_us =
                avg_us(&stats, "kv_update") / config.n_layers as u64;
            timing.flash_attn_us =
                avg_us(&stats, "flash_attn") / config.n_layers as u64;
            timing.gemv_o_us =
                avg_us(&stats, "gemv_o") / config.n_layers as u64;
            timing.rms_norm_ffn_us =
                avg_us(&stats, "rms_norm_ffn") / config.n_layers as u64;
            timing.quant_ffn_us =
                avg_us(&stats, "quantize_ffn") / config.n_layers as u64;
            timing.gemv_gate_us =
                avg_us(&stats, "gemv_gate") / config.n_layers as u64;
            timing.gemv_up_us =
                avg_us(&stats, "gemv_up") / config.n_layers as u64;
            timing.swiglu_us =
                avg_us(&stats, "swiglu") / config.n_layers as u64;
            timing.gemv_down_us =
                avg_us(&stats, "gemv_down") / config.n_layers as u64;

            timing.total_layer_us = timing.rms_norm_attn_us
                + timing.quant_input_us
                + timing.gemv_q_us
                + timing.gemv_k_us
                + timing.gemv_v_us
                + timing.qk_norm_us
                + timing.rope_us
                + timing.kv_update_us
                + timing.flash_attn_us
                + timing.gemv_o_us
                + timing.rms_norm_ffn_us
                + timing.quant_ffn_us
                + timing.gemv_gate_us
                + timing.gemv_up_us
                + timing.swiglu_us
                + timing.gemv_down_us;
        }

        timings.push(timing);
        println!(
            "  Iteration {}/{}: {:.2} ms",
            iter + 1,
            args.iterations,
            decode_time.as_secs_f64() * 1000.0
        );
    }

    // Average and print results
    let avg = average_timings(&timings);
    print_breakdown(&avg, &config, args.detail);
}

fn avg_us(stats: &infer_train::inference::TimingStats, name: &str) -> u64 {
    stats.ops.get(name).map(|t| t.total_us).unwrap_or(0)
}

fn average_timings(timings: &[DecodeTiming]) -> DecodeTiming {
    if timings.is_empty() {
        return DecodeTiming::default();
    }
    let n = timings.len() as u64;
    DecodeTiming {
        rms_norm_attn_us: timings
            .iter()
            .map(|t| t.rms_norm_attn_us)
            .sum::<u64>()
            / n,
        quant_input_us: timings.iter().map(|t| t.quant_input_us).sum::<u64>()
            / n,
        gemv_q_us: timings.iter().map(|t| t.gemv_q_us).sum::<u64>() / n,
        gemv_k_us: timings.iter().map(|t| t.gemv_k_us).sum::<u64>() / n,
        gemv_v_us: timings.iter().map(|t| t.gemv_v_us).sum::<u64>() / n,
        qk_norm_us: timings.iter().map(|t| t.qk_norm_us).sum::<u64>() / n,
        rope_us: timings.iter().map(|t| t.rope_us).sum::<u64>() / n,
        kv_update_us: timings.iter().map(|t| t.kv_update_us).sum::<u64>() / n,
        flash_attn_us: timings.iter().map(|t| t.flash_attn_us).sum::<u64>() / n,
        gemv_o_us: timings.iter().map(|t| t.gemv_o_us).sum::<u64>() / n,
        rms_norm_ffn_us: timings.iter().map(|t| t.rms_norm_ffn_us).sum::<u64>()
            / n,
        quant_ffn_us: timings.iter().map(|t| t.quant_ffn_us).sum::<u64>() / n,
        gemv_gate_us: timings.iter().map(|t| t.gemv_gate_us).sum::<u64>() / n,
        gemv_up_us: timings.iter().map(|t| t.gemv_up_us).sum::<u64>() / n,
        swiglu_us: timings.iter().map(|t| t.swiglu_us).sum::<u64>() / n,
        gemv_down_us: timings.iter().map(|t| t.gemv_down_us).sum::<u64>() / n,
        total_layer_us: timings.iter().map(|t| t.total_layer_us).sum::<u64>()
            / n,
        total_decode_us: timings.iter().map(|t| t.total_decode_us).sum::<u64>()
            / n,
    }
}

fn print_breakdown(
    timing: &DecodeTiming,
    config: &infer_train::inference::ModelConfig,
    detail: bool,
) {
    println!("\n=== Decode Breakdown (per layer average) ===");
    println!("{:<20} {:>10} {:>10}", "Operation", "Time (us)", "% of layer");
    println!("{}", "-".repeat(42));

    if detail {
        println!(
            "{:<20} {:>10.1} {:>10.1}%",
            "rms_norm_attn",
            timing.rms_norm_attn_us,
            pct(timing.rms_norm_attn_us, timing.total_layer_us)
        );
        println!(
            "{:<20} {:>10.1} {:>10.1}%",
            "quant_input",
            timing.quant_input_us,
            pct(timing.quant_input_us, timing.total_layer_us)
        );
        println!(
            "{:<20} {:>10.1} {:>10.1}%",
            "gemv_q",
            timing.gemv_q_us,
            pct(timing.gemv_q_us, timing.total_layer_us)
        );
        println!(
            "{:<20} {:>10.1} {:>10.1}%",
            "gemv_k",
            timing.gemv_k_us,
            pct(timing.gemv_k_us, timing.total_layer_us)
        );
        println!(
            "{:<20} {:>10.1} {:>10.1}%",
            "gemv_v",
            timing.gemv_v_us,
            pct(timing.gemv_v_us, timing.total_layer_us)
        );
        println!(
            "{:<20} {:>10.1} {:>10.1}%",
            "qk_norm",
            timing.qk_norm_us,
            pct(timing.qk_norm_us, timing.total_layer_us)
        );
        println!(
            "{:<20} {:>10.1} {:>10.1}%",
            "rope",
            timing.rope_us,
            pct(timing.rope_us, timing.total_layer_us)
        );
        println!(
            "{:<20} {:>10.1} {:>10.1}%",
            "kv_update",
            timing.kv_update_us,
            pct(timing.kv_update_us, timing.total_layer_us)
        );
        println!(
            "{:<20} {:>10.1} {:>10.1}%",
            "flash_attn",
            timing.flash_attn_us,
            pct(timing.flash_attn_us, timing.total_layer_us)
        );
        println!(
            "{:<20} {:>10.1} {:>10.1}%",
            "gemv_o",
            timing.gemv_o_us,
            pct(timing.gemv_o_us, timing.total_layer_us)
        );
        println!(
            "{:<20} {:>10.1} {:>10.1}%",
            "rms_norm_ffn",
            timing.rms_norm_ffn_us,
            pct(timing.rms_norm_ffn_us, timing.total_layer_us)
        );
        println!(
            "{:<20} {:>10.1} {:>10.1}%",
            "quant_ffn",
            timing.quant_ffn_us,
            pct(timing.quant_ffn_us, timing.total_layer_us)
        );
        println!(
            "{:<20} {:>10.1} {:>10.1}%",
            "gemv_gate",
            timing.gemv_gate_us,
            pct(timing.gemv_gate_us, timing.total_layer_us)
        );
        println!(
            "{:<20} {:>10.1} {:>10.1}%",
            "gemv_up",
            timing.gemv_up_us,
            pct(timing.gemv_up_us, timing.total_layer_us)
        );
        println!(
            "{:<20} {:>10.1} {:>10.1}%",
            "swiglu",
            timing.swiglu_us,
            pct(timing.swiglu_us, timing.total_layer_us)
        );
        println!(
            "{:<20} {:>10.1} {:>10.1}%",
            "gemv_down",
            timing.gemv_down_us,
            pct(timing.gemv_down_us, timing.total_layer_us)
        );
    }

    // Aggregated categories
    let gemv_qkv = timing.gemv_q_us + timing.gemv_k_us + timing.gemv_v_us;
    let gemv_ffn =
        timing.gemv_gate_us + timing.gemv_up_us + timing.gemv_down_us;
    let total_gemv = gemv_qkv + timing.gemv_o_us + gemv_ffn;

    println!("{}", "-".repeat(42));
    println!(
        "{:<20} {:>10.1} {:>10.1}%",
        "GEMV Q/K/V",
        gemv_qkv,
        pct(gemv_qkv, timing.total_layer_us)
    );
    println!(
        "{:<20} {:>10.1} {:>10.1}%",
        "GEMV O",
        timing.gemv_o_us,
        pct(timing.gemv_o_us, timing.total_layer_us)
    );
    println!(
        "{:<20} {:>10.1} {:>10.1}%",
        "GEMV Gate/Up/Down",
        gemv_ffn,
        pct(gemv_ffn, timing.total_layer_us)
    );
    println!(
        "{:<20} {:>10.1} {:>10.1}%",
        "Total GEMV",
        total_gemv,
        pct(total_gemv, timing.total_layer_us)
    );
    println!(
        "{:<20} {:>10.1} {:>10.1}%",
        "Other",
        timing.total_layer_us - total_gemv,
        pct(timing.total_layer_us - total_gemv, timing.total_layer_us)
    );
    println!("{}", "-".repeat(42));
    println!("{:<20} {:>10.1} us", "Total per layer", timing.total_layer_us);
    println!("{:<20} {:>10.1} us", "Total decode", timing.total_decode_us);

    // Decode throughput
    let decode_ms = timing.total_decode_us as f64 / 1000.0;
    let tps = 16.0 / (decode_ms / 1000.0);
    println!("\nDecode throughput: {:.1} t/s", tps);

    // Bandwidth estimation
    let hidden_size = config.hidden_size;
    let intermediate_size = config.intermediate_size;
    let n_layers = config.n_layers;

    // Weight bytes per token (approximate)
    // Q/K/V: 3 * hidden * hidden
    // O: hidden * hidden
    // Gate/Up: 2 * hidden * intermediate
    // Down: intermediate * hidden
    let bytes_per_layer = (4 * hidden_size * hidden_size
        + 3 * hidden_size * intermediate_size) as f64;
    let total_bytes = bytes_per_layer * n_layers as f64;

    // Assume Q4_K average 0.5 bytes per element
    let weight_bytes = total_bytes * 0.5;

    // Bandwidth = weight_bytes / time
    let bandwidth_gbs =
        weight_bytes / (timing.total_decode_us as f64 / 1_000_000.0) / 1e9;

    println!("\n=== Bandwidth Estimation ===");
    println!("Weight bytes per token: {:.1} MB", weight_bytes / 1e6);
    println!("Achieved bandwidth: {:.1} GB/s", bandwidth_gbs);
    println!(
        "Memory bandwidth utilization: {:.1}% (of 400 GB/s theoretical)",
        bandwidth_gbs / 400.0 * 100.0
    );
}

fn pct(part: u64, total: u64) -> f64 {
    if total == 0 { 0.0 } else { part as f64 / total as f64 * 100.0 }
}

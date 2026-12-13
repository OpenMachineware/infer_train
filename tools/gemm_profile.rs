// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

//! GEMM performance profiling tool
//!
//! Usage:
//!   infer-train-gemm-profile -m <model.gguf>

use clap::Parser;
use infer_train::inference::SimpleModel;
use infer_train::model::GGUFFile;
use infer_train::tokenizer::create_tokenizer;
use infer_train::types::{BlockQ8_0, BlockQ8_K};
use std::time::Instant;

/// GEMM profiling tool
#[derive(Parser, Debug)]
#[command(name = "infer-train-gemm-profile")]
struct Args {
    /// Model path (GGUF file)
    #[arg(short = 'm', long)]
    model: String,

    /// Number of tokens for batch test
    #[arg(short = 'n', long, default_value = "512")]
    n_tokens: usize,

    /// Number of threads
    #[arg(short = 't', long, default_value = "8")]
    threads: usize,

    /// Number of repetitions
    #[arg(short = 'r', long, default_value = "3")]
    reps: usize,
}

fn main() {
    let args = Args::parse();

    // Load model
    let gguf = GGUFFile::load(&args.model).expect("Failed to load GGUF");
    let meta =
        gguf.tokenizer_metadata().expect("Failed to get tokenizer metadata");
    let tokenizer = create_tokenizer(meta).expect("Failed to create tokenizer");
    let model = SimpleModel::load(&args.model, tokenizer)
        .expect("Failed to load model");

    let config = model.config();
    let hidden_size = config.hidden_size;
    let intermediate_size = config.intermediate_size;
    let n_heads = config.n_heads;
    let n_kv_heads = config.n_kv_heads;
    let head_dim = config.head_dim();

    println!("=== Model Configuration ===");
    println!("hidden_size: {}", hidden_size);
    println!("intermediate_size: {}", intermediate_size);
    println!("n_heads: {}", n_heads);
    println!("n_kv_heads: {}", n_kv_heads);
    println!("head_dim: {}", head_dim);
    println!();

    // Get tensor info for layer 0
    let gate_weight = model.get_tensor_meta("blk.0.ffn_gate.weight").unwrap();
    let up_weight = model.get_tensor_meta("blk.0.ffn_up.weight").unwrap();
    let down_weight = model.get_tensor_meta("blk.0.ffn_down.weight").unwrap();
    let q_weight = model.get_tensor_meta("blk.0.attn_q.weight").unwrap();
    let k_weight = model.get_tensor_meta("blk.0.attn_k.weight").unwrap();
    let v_weight = model.get_tensor_meta("blk.0.attn_v.weight").unwrap();
    let o_weight = model.get_tensor_meta("blk.0.attn_output.weight").unwrap();

    println!("=== Weight Tensor Info ===");
    println!(
        "gate: stride={}, type={:?}",
        gate_weight.strides.get(1).copied().unwrap_or(0),
        gate_weight.quant_type
    );
    println!(
        "up: stride={}, type={:?}",
        up_weight.strides.get(1).copied().unwrap_or(0),
        up_weight.quant_type
    );
    println!(
        "down: stride={}, type={:?}",
        down_weight.strides.get(1).copied().unwrap_or(0),
        down_weight.quant_type
    );
    println!(
        "q: stride={}, type={:?}",
        q_weight.strides.get(1).copied().unwrap_or(0),
        q_weight.quant_type
    );
    println!(
        "k: stride={}, type={:?}",
        k_weight.strides.get(1).copied().unwrap_or(0),
        k_weight.quant_type
    );
    println!(
        "v: stride={}, type={:?}",
        v_weight.strides.get(1).copied().unwrap_or(0),
        v_weight.quant_type
    );
    println!(
        "o: stride={}, type={:?}",
        o_weight.strides.get(1).copied().unwrap_or(0),
        o_weight.quant_type
    );
    println!();

    // Profile each GEMM
    println!(
        "=== GEMM Timing ({} tokens, {} threads) ===",
        args.n_tokens, args.threads
    );
    println!(
        "{:<20} {:>10} {:>12} {:>12} {:>12}",
        "Operation", "Reps", "Total(ms)", "Avg(ms)", "GFLOPS"
    );
    println!("{}", "-".repeat(70));

    // Quantization buffers (reused across calls)
    let mut quant_buf_q8_0: Vec<BlockQ8_0> = Vec::new();
    let mut quant_buf_q8_k: Vec<BlockQ8_K> = Vec::new();

    // Profile gate projection
    profile_gemm(
        "gate_proj",
        &model,
        "blk.0.ffn_gate.weight",
        hidden_size,
        intermediate_size,
        args.n_tokens,
        args.threads,
        args.reps,
        &mut quant_buf_q8_0,
        &mut quant_buf_q8_k,
    );
    profile_gemm(
        "up_proj",
        &model,
        "blk.0.ffn_up.weight",
        hidden_size,
        intermediate_size,
        args.n_tokens,
        args.threads,
        args.reps,
        &mut quant_buf_q8_0,
        &mut quant_buf_q8_k,
    );

    // Profile down projection (different size)
    let _ffn_output_size = intermediate_size; // after swiglu
    profile_gemm(
        "down_proj",
        &model,
        "blk.0.ffn_down.weight",
        intermediate_size,
        hidden_size,
        args.n_tokens,
        args.threads,
        args.reps,
        &mut quant_buf_q8_0,
        &mut quant_buf_q8_k,
    );

    // Profile Q/K/V projections
    profile_gemm(
        "q_proj",
        &model,
        "blk.0.attn_q.weight",
        hidden_size,
        n_heads * head_dim,
        args.n_tokens,
        args.threads,
        args.reps,
        &mut quant_buf_q8_0,
        &mut quant_buf_q8_k,
    );
    profile_gemm(
        "k_proj",
        &model,
        "blk.0.attn_k.weight",
        hidden_size,
        n_kv_heads * head_dim,
        args.n_tokens,
        args.threads,
        args.reps,
        &mut quant_buf_q8_0,
        &mut quant_buf_q8_k,
    );
    profile_gemm(
        "v_proj",
        &model,
        "blk.0.attn_v.weight",
        hidden_size,
        n_kv_heads * head_dim,
        args.n_tokens,
        args.threads,
        args.reps,
        &mut quant_buf_q8_0,
        &mut quant_buf_q8_k,
    );

    // Profile output projection
    profile_gemm(
        "o_proj",
        &model,
        "blk.0.attn_output.weight",
        n_heads * head_dim,
        hidden_size,
        args.n_tokens,
        args.threads,
        args.reps,
        &mut quant_buf_q8_0,
        &mut quant_buf_q8_k,
    );
}

fn profile_gemm(
    name: &str,
    model: &SimpleModel,
    weight_name: &str,
    in_features: usize,
    out_features: usize,
    n_tokens: usize,
    n_threads: usize,
    reps: usize,
    quant_buf_q8_0: &mut Vec<BlockQ8_0>,
    quant_buf_q8_k: &mut Vec<BlockQ8_K>,
) {
    let weight_meta = model.get_tensor_meta(weight_name).unwrap();
    let weight_data = model.get_tensor(weight_name).unwrap();
    let stride = weight_meta.strides.get(1).copied().unwrap_or(0) as usize;

    // Create input buffer (n_tokens * in_features)
    let mut input = vec![0.0f32; n_tokens * in_features];
    for i in 0..input.len() {
        input[i] = (i as f32 % 2.0) - 1.0;
    }

    // Create output buffer
    let mut output = vec![0.0f32; out_features * n_tokens];

    // Warmup
    for _ in 0..2 {
        let _ = infer_train::backend::arm::linear::linear_f32_batch(
            &input,
            weight_data,
            weight_meta.quant_type,
            stride,
            &mut output,
            out_features,
            in_features,
            n_tokens,
            n_threads,
            quant_buf_q8_0,
            quant_buf_q8_k,
        );
    }

    // Measure
    let start = Instant::now();
    for _ in 0..reps {
        let _ = infer_train::backend::arm::linear::linear_f32_batch(
            &input,
            weight_data,
            weight_meta.quant_type,
            stride,
            &mut output,
            out_features,
            in_features,
            n_tokens,
            n_threads,
            quant_buf_q8_0,
            quant_buf_q8_k,
        );
    }
    let total_ms = start.elapsed().as_millis() as f64;
    let avg_ms = total_ms / reps as f64;

    // Calculate GFLOPS: 2 * M * N * K operations per GEMM
    // M = out_features, N = n_tokens, K = in_features
    let flops =
        2.0 * out_features as f64 * n_tokens as f64 * in_features as f64;
    let gflops = flops * reps as f64 / (total_ms / 1000.0) / 1e9;

    println!(
        "{:<20} {:>10} {:>12.2} {:>12.2} {:>12.2}",
        name, reps, total_ms, avg_ms, gflops
    );
}

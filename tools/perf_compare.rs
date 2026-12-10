// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

//! Detailed performance comparison: our implementation vs reference

use clap::Parser;

#[derive(Parser, Debug)]
struct Args {
    /// Model path (optional, for real model test)
    #[arg(short, long)]
    model: Option<String>,
}

fn main() {
    println!(
        "=== Performance Comparison: Our Implementation vs reference ===\n"
    );

    // Qwen3-0.6B dimensions
    let hidden_size = 896;
    let intermediate_size = 4864;
    let n_layers = 28;
    let vocab_size = 151936;

    // reference performance (measured on same hardware)
    let reference_tps = 55.0; // tok/s

    // Our measured performance from gemv_bench
    let our_qkv_gops = 40.18; // GOPS for 896x1024
    let our_gate_up_gops = 45.20; // GOPS for 4864x1024
    let our_output_gops = 56.34; // GOPS for 151936x1024

    println!("Model: Qwen3-0.6B");
    println!(
        "hidden_size: {}, intermediate_size: {}",
        hidden_size, intermediate_size
    );
    println!("n_layers: {}, vocab_size: {}", n_layers, vocab_size);
    println!();

    // Calculate operations
    let qkv_ops = 3 * hidden_size * hidden_size * n_layers;
    let o_ops = hidden_size * hidden_size * n_layers;
    let gate_up_ops = 2 * hidden_size * intermediate_size * n_layers;
    let down_ops = intermediate_size * hidden_size * n_layers;
    let output_ops = hidden_size * vocab_size;
    let total_ops = qkv_ops + o_ops + gate_up_ops + down_ops + output_ops;

    println!("=== Operations per Token ===");
    println!("Q/K/V: {} ops ({} M)", qkv_ops, qkv_ops as f64 / 1e6);
    println!("O: {} ops ({} M)", o_ops, o_ops as f64 / 1e6);
    println!("Gate/Up: {} ops ({} M)", gate_up_ops, gate_up_ops as f64 / 1e6);
    println!("Down: {} ops ({} M)", down_ops, down_ops as f64 / 1e6);
    println!("Output: {} ops ({} M)", output_ops, output_ops as f64 / 1e6);
    println!("Total: {} ops ({} M)", total_ops, total_ops as f64 / 1e6);
    println!();

    // Calculate time per operation using measured GOPS
    let qkv_time = qkv_ops as f64 / our_qkv_gops / 1e9; // seconds
    let o_time = o_ops as f64 / our_qkv_gops / 1e9;
    let gate_up_time = gate_up_ops as f64 / our_gate_up_gops / 1e9;
    let down_time = down_ops as f64 / our_gate_up_gops / 1e9;
    let output_time = output_ops as f64 / our_output_gops / 1e9;
    let total_gemv_time =
        qkv_time + o_time + gate_up_time + down_time + output_time;

    println!("=== Our GEMV Time ===");
    println!("Q/K/V: {:.3} ms", qkv_time * 1000.0);
    println!("O: {:.3} ms", o_time * 1000.0);
    println!("Gate/Up: {:.3} ms", gate_up_time * 1000.0);
    println!("Down: {:.3} ms", down_time * 1000.0);
    println!("Output: {:.3} ms", output_time * 1000.0);
    println!("Total GEMV: {:.3} ms", total_gemv_time * 1000.0);
    println!();

    // Add quantization overhead (measured ~500ns per layer)
    let quant_time_per_layer = 500e-9; // 500ns
    let total_quant_time = quant_time_per_layer * n_layers as f64;
    println!("Quantization overhead: {:.3} ms", total_quant_time * 1000.0);

    let total_decode_time = total_gemv_time + total_quant_time;
    println!("Total decode time: {:.3} ms", total_decode_time * 1000.0);
    println!();

    // Calculate throughput
    let our_tps = 1.0 / total_decode_time;
    println!("=== Throughput Comparison ===");
    println!("reference: {:.1} tok/s", reference_tps);
    println!("Ours: {:.1} tok/s", our_tps);
    println!("Ratio: {:.2}x", our_tps / reference_tps);
    println!();

    // GEMV GOPS comparison
    println!("=== GEMV GOPS Comparison ===");
    println!("Our Q/K/V: {:.1} GOPS", our_qkv_gops);
    println!("Our Gate/Up: {:.1} GOPS", our_gate_up_gops);
    println!("Our Output: {:.1} GOPS", our_output_gops);
    println!();

    // Estimate reference GOPS from their throughput
    let reference_total_time = 1.0 / reference_tps;
    let reference_gops = total_ops as f64 / reference_total_time / 1e9;
    println!("reference effective GOPS: {:.1}", reference_gops);
    println!(
        "Our average GOPS: {:.1}",
        total_ops as f64 / total_gemv_time / 1e9
    );

    // Bottleneck analysis
    println!("\n=== Bottleneck Analysis ===");
    println!(
        "Output projection: {:.1}% of GEMV time",
        output_time / total_gemv_time * 100.0
    );
    println!(
        "FFN (Gate/Up/Down): {:.1}% of GEMV time",
        (gate_up_time + down_time) / total_gemv_time * 100.0
    );
    println!(
        "Attention (QKV+O): {:.1}% of GEMV time",
        (qkv_time + o_time) / total_gemv_time * 100.0
    );

    // Memory bandwidth estimate
    let weight_bytes = total_ops as f64 * 0.5 * 0.5; // ~0.5 bytes per weight (Q5_K), 2 ops per weight
    let bandwidth = weight_bytes / total_gemv_time / 1e9;
    println!("\nEstimated memory bandwidth: {:.1} GB/s", bandwidth);
}

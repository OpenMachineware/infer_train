// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

//! Analyze overhead from quantization and non-GEMV operations

use std::time::Instant;

#[cfg(target_arch = "aarch64")]
fn main() {
    use infer_train::backend::arm::quant::quantize_q8_k;
    use infer_train::types::{BlockQ8_K, QK_K};

    println!("=== Overhead Analysis ===\n");

    // Model dimensions
    let hidden_size = 896;
    let intermediate_size = 4864;

    // Quantization overhead per layer
    println!("=== Quantization Overhead ===");
    println!("Per token, we need to quantize:");
    println!("  - Input: {} elements", hidden_size);
    println!("  - FFN intermediate: {} elements", intermediate_size * 2);
    println!();

    // Create test data
    let input: Vec<f32> =
        (0..hidden_size).map(|i| (i as f32 % 2.0) - 1.0).collect();
    let ffn_inter: Vec<f32> =
        (0..intermediate_size * 2).map(|i| (i as f32 % 2.0) - 1.0).collect();

    let nb_input = (hidden_size + QK_K - 1) / QK_K;
    let nb_ffn = (intermediate_size * 2 + QK_K - 1) / QK_K;

    let mut quant_input: Vec<BlockQ8_K> =
        vec![unsafe { std::mem::zeroed() }; nb_input];
    let mut quant_ffn: Vec<BlockQ8_K> =
        vec![unsafe { std::mem::zeroed() }; nb_ffn];

    // Warmup
    for _ in 0..100 {
        quantize_q8_k(&input, &mut quant_input);
        quantize_q8_k(&ffn_inter, &mut quant_ffn);
    }

    // Benchmark input quantization
    let reps = 10000;
    let start = Instant::now();
    for _ in 0..reps {
        quantize_q8_k(&input, &mut quant_input);
    }
    let input_quant_us = start.elapsed().as_micros() as f64 / reps as f64;

    // Benchmark FFN quantization
    let start = Instant::now();
    for _ in 0..reps {
        quantize_q8_k(&ffn_inter, &mut quant_ffn);
    }
    let ffn_quant_us = start.elapsed().as_micros() as f64 / reps as f64;

    println!(
        "Input quantization ({} elements): {:.2} us",
        hidden_size, input_quant_us
    );
    println!(
        "FFN quantization ({} elements): {:.2} us",
        intermediate_size * 2,
        ffn_quant_us
    );

    let total_quant_per_layer = input_quant_us + ffn_quant_us;
    println!("Total quantization per layer: {:.2} us", total_quant_per_layer);

    let total_quant_time = total_quant_per_layer * 28.0;
    println!(
        "Total quantization all layers: {:.2} us ({:.2} ms)",
        total_quant_time,
        total_quant_time / 1000.0
    );
    println!();

    // Compare with GEMV time
    println!("=== Time Breakdown ===");
    let gemv_time_per_layer = 831.49; // from previous analysis
    let gemv_total = gemv_time_per_layer * 28.0;
    let output_proj_time = 4225.0; // from benchmark

    let total_time = gemv_total + output_proj_time + total_quant_time;
    println!(
        "GEMV (all layers): {:.2} ms ({:.1}%)",
        gemv_total / 1000.0,
        gemv_total / total_time * 100.0
    );
    println!(
        "Output projection: {:.2} ms ({:.1}%)",
        output_proj_time / 1000.0,
        output_proj_time / total_time * 100.0
    );
    println!(
        "Quantization: {:.2} ms ({:.1}%)",
        total_quant_time / 1000.0,
        total_quant_time / total_time * 100.0
    );
    println!("Total: {:.2} ms", total_time / 1000.0);
    println!();

    let throughput = 1000.0 / (total_time / 1000.0);
    println!("Estimated throughput: {:.1} tok/s", throughput);
    println!("reference: ~55 tok/s");
    println!();

    // Other overhead
    println!("=== Other Overhead (estimated) ===");
    println!("RMSNorm: ~0.5 us per layer × 3 = 42 us total");
    println!("RoPE: ~1 us per layer = 28 us total");
    println!("Softmax: ~1 us per layer = 28 us total");
    println!("SiLU: ~2 us per layer = 56 us total");
    println!("KV cache update: ~2 us per layer = 56 us total");
    println!("Estimated other overhead: ~210 us (0.21 ms)");
    println!();

    let final_time = total_time + 210.0;
    let final_throughput = 1000.0 / (final_time / 1000.0);
    println!(
        "Final estimate: {:.2} ms, {:.1} tok/s",
        final_time / 1000.0,
        final_throughput
    );
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

//! Performance report generator
//! Compares our implementation with theoretical optimum

fn main() {
    println!("=== GEMV Performance Analysis Report ===\n");

    // Model configuration (Qwen3-0.6B)
    let hidden_size = 896;
    let intermediate_size = 4864;
    let n_layers = 28;
    let vocab_size = 151936;
    let n_heads = 14;
    let head_dim = 64;

    println!("Model: Qwen3-0.6B");
    println!("hidden_size: {}", hidden_size);
    println!("intermediate_size: {}", intermediate_size);
    println!("n_layers: {}", n_layers);
    println!("vocab_size: {}", vocab_size);
    println!();

    // Calculate ops per layer
    let qkv_ops = 3 * hidden_size * hidden_size;
    let o_ops = hidden_size * hidden_size;
    let gate_up_ops = 2 * hidden_size * intermediate_size;
    let down_ops = intermediate_size * hidden_size;
    let layer_ops = qkv_ops + o_ops + gate_up_ops + down_ops;

    println!("=== Operations per decode step ===");
    println!(
        "Q/K/V projection: {} ops ({} x {} x 3)",
        qkv_ops, hidden_size, hidden_size
    );
    println!("O projection: {} ops", o_ops);
    println!("Gate/Up projection: {} ops", gate_up_ops);
    println!("Down projection: {} ops", down_ops);
    println!("Per layer: {} ops ({:.1} M)", layer_ops, layer_ops as f64 / 1e6);

    let total_layer_ops = layer_ops * n_layers;
    let output_proj_ops = hidden_size * vocab_size;
    let total_ops = total_layer_ops + output_proj_ops;

    println!(
        "All layers: {} ops ({:.1} M)",
        total_layer_ops,
        total_layer_ops as f64 / 1e6
    );
    println!(
        "Output projection: {} ops ({:.1} M, {:.1}%)",
        output_proj_ops,
        output_proj_ops as f64 / 1e6,
        output_proj_ops as f64 / total_ops as f64 * 100.0
    );
    println!(
        "Total per token: {} ops ({:.1} M)\n",
        total_ops,
        total_ops as f64 / 1e6
    );

    // Measured performance
    let ns_per_q5k_block = 14.0; // from benchmark (64 blocks)
    let bytes_per_q5k_block = 176 + 292; // weight + input
    let bytes_per_q8k_block = 292;

    // Estimate time for each operation
    let blocks_qkv = hidden_size / 256 * hidden_size / 256; // 896 / 256 = 3.5 ≈ 4 blocks per row
    let qkv_blocks = 3 * hidden_size * (hidden_size / 256); // rows × blocks_per_row
    let o_blocks = hidden_size * (hidden_size / 256);
    let gate_up_blocks = 2 * hidden_size * (intermediate_size / 256);
    let down_blocks = intermediate_size * (hidden_size / 256);
    let output_proj_blocks = vocab_size * (hidden_size / 256);

    println!("=== Block counts (Q5_K, 256 elements per block) ===");
    println!(
        "Q/K/V: {} blocks per projection",
        hidden_size * (hidden_size / 256)
    );
    println!(
        "Gate/Up: {} blocks per projection",
        hidden_size * (intermediate_size / 256)
    );
    println!("Down: {} blocks", down_blocks);
    println!("Output proj: {} blocks", output_proj_blocks);
    println!();

    // Estimate time per layer (per projection)
    let time_qkv = (3 * hidden_size * (hidden_size / 256)) as f64
        * ns_per_q5k_block
        / 1000.0; // us
    let time_o =
        (hidden_size * (hidden_size / 256)) as f64 * ns_per_q5k_block / 1000.0;
    let time_gate_up = (2 * hidden_size * (intermediate_size / 256)) as f64
        * ns_per_q5k_block
        / 1000.0;
    let time_down = (intermediate_size * (hidden_size / 256)) as f64
        * ns_per_q5k_block
        / 1000.0;
    let time_output =
        (vocab_size * (hidden_size / 256)) as f64 * ns_per_q5k_block / 1000.0;

    let per_layer_time = time_qkv + time_o + time_gate_up + time_down;
    let all_layers_time = per_layer_time * n_layers as f64;
    let total_time_us = all_layers_time + time_output;

    println!("=== Estimated time (Q5_K) ===");
    println!("Q/K/V per layer: {:.2} us", time_qkv);
    println!("O per layer: {:.2} us", time_o);
    println!("Gate/Up per layer: {:.2} us", time_gate_up);
    println!("Down per layer: {:.2} us", time_down);
    println!("Per layer total: {:.2} us", per_layer_time);
    println!(
        "All layers: {:.2} us ({:.2} ms)",
        all_layers_time,
        all_layers_time / 1000.0
    );
    println!(
        "Output projection: {:.2} us ({:.2} ms)",
        time_output,
        time_output / 1000.0
    );
    println!("Total: {:.2} ms", total_time_us / 1000.0);
    println!();

    // Throughput
    let tokens_per_sec = 1000.0 / (total_time_us / 1000.0);
    let gops = total_ops as f64 / (total_time_us * 1e-6) / 1e9;

    println!("=== Performance ===");
    println!("Estimated throughput: {:.1} tok/s", tokens_per_sec);
    println!("Estimated GOPS: {:.2}", gops);
    println!();

    // Compare with reference (measured ~55 tok/s single thread)
    let reference_tps = 55.0;
    println!("=== Comparison ===");
    println!("reference single thread: ~{:.0} tok/s", reference_tps);
    println!("Our estimate: {:.1} tok/s", tokens_per_sec);
    println!("Ratio: {:.2}x", tokens_per_sec / reference_tps);
    println!();

    // Bottleneck analysis
    println!("=== Bottleneck Analysis ===");
    let output_pct = time_output / total_time_us * 100.0;
    println!("Output projection: {:.1}% of total time", output_pct);
    println!(
        "Attention (all layers): {:.1}%",
        (time_qkv + time_o) * n_layers as f64 / total_time_us * 100.0
    );
    println!(
        "FFN (all layers): {:.1}%",
        (time_gate_up + time_down) * n_layers as f64 / total_time_us * 100.0
    );
    println!();

    // Memory bandwidth
    let weight_bytes_per_token = total_ops as f64 / 2.0 * 0.5; // ~0.5 bytes per weight (Q5_K)
    let mem_bw = weight_bytes_per_token / (total_time_us * 1e-6) / 1e9;
    println!("Estimated memory bandwidth: {:.1} GB/s", mem_bw);
}

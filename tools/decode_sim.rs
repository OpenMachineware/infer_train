// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

//! Simulate complete decode path with quantization overhead
//! To accurately measure real throughput

use infer_train::backend::arm::gemv::gemv_q5_k_transposed;
use infer_train::backend::arm::quant::quantize_q8_k;
use infer_train::types::{BlockQ5_K, BlockQ8_K, QK_K};
use rand::Rng;
use std::time::Instant;

fn time_gemv(
    name: &str,
    weight: &[u8],
    row_stride: usize,
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_threads: usize,
    reps: usize,
) -> f64 {
    let start = Instant::now();
    for _ in 0..reps {
        unsafe {
            gemv_q5_k_transposed(
                weight,
                row_stride,
                input,
                output,
                out_features,
                in_features,
                n_threads,
            );
        }
    }
    let time_us = start.elapsed().as_nanos() as f64 / reps as f64 / 1000.0;
    let gops = (out_features * in_features) as f64 / (time_us * 1e-6) / 1e9;
    println!(
        "{}: {:.2} us ({:.1} GOPS, {:.2} ns/row)",
        name,
        time_us,
        gops,
        time_us * 1000.0 / out_features as f64
    );
    time_us
}

fn main() {
    println!("=== Complete Decode Path Simulation ===\n");

    // Qwen3-0.6B dimensions
    let hidden_size = 896;
    let intermediate_size = 4864;
    let n_layers = 28;
    let vocab_size = 151936;

    let nb_hidden = (hidden_size + QK_K - 1) / QK_K; // Round up
    let nb_intermediate = (intermediate_size + QK_K - 1) / QK_K; // Round up

    println!("Model: Qwen3-0.6B");
    println!(
        "hidden_size: {}, intermediate_size: {}",
        hidden_size, intermediate_size
    );
    println!(
        "nb_hidden: {} (blocks per row), nb_intermediate: {}",
        nb_hidden, nb_intermediate
    );
    println!("QK_K: {}", QK_K);
    println!();

    // Block size
    let q5k_block_size = std::mem::size_of::<BlockQ5_K>();

    // Allocate weights with random data (more realistic memory access pattern)
    let mut rng = rand::thread_rng();
    let create_weights = |nb_rows: usize,
                          nb_cols: usize,
                          rng: &mut rand::rngs::ThreadRng|
     -> Vec<u8> {
        let size = nb_rows * nb_cols * q5k_block_size;
        let mut data = vec![0u8; size];
        rng.fill(&mut data[..]);
        data
    };

    let qkv_weight = create_weights(3 * hidden_size, nb_hidden, &mut rng);
    let o_weight = create_weights(hidden_size, nb_hidden, &mut rng);
    let gate_up_weight =
        create_weights(2 * intermediate_size, nb_hidden, &mut rng);
    let down_weight = create_weights(hidden_size, nb_intermediate, &mut rng);
    let output_weight = create_weights(vocab_size, nb_hidden, &mut rng);

    let row_stride_hidden = nb_hidden * q5k_block_size;
    let row_stride_intermediate = nb_intermediate * q5k_block_size;

    // Allocate input/output buffers with random data
    let input_f32: Vec<f32> =
        (0..hidden_size).map(|_| rng.r#gen::<f32>() - 0.5).collect();
    let mut input_q8k = vec![unsafe { std::mem::zeroed() }; nb_hidden];
    let mut output_buf =
        vec![0.0f32; vocab_size.max(intermediate_size).max(hidden_size)];

    // Warm up
    for _ in 0..3 {
        quantize_q8_k(&input_f32, &mut input_q8k);
        unsafe {
            gemv_q5_k_transposed(
                &output_weight,
                row_stride_hidden,
                &input_q8k,
                &mut output_buf,
                vocab_size,
                hidden_size,
                8,
            );
        }
    }

    // Time quantization
    let quant_reps = 100;
    let start = Instant::now();
    for _ in 0..quant_reps {
        quantize_q8_k(&input_f32, &mut input_q8k);
    }
    let quant_time_ns = start.elapsed().as_nanos() as f64 / quant_reps as f64;
    println!("Quantization time: {:.2} ns", quant_time_ns);

    println!("\n=== GEMV Timing (with parallel for output_proj) ===");

    let qkv_time = time_gemv(
        "Q/K/V (3x896x896)",
        &qkv_weight,
        row_stride_hidden,
        &input_q8k,
        &mut output_buf,
        3 * hidden_size,
        hidden_size,
        1,
        100,
    );

    let o_time = time_gemv(
        "O projection",
        &o_weight,
        row_stride_hidden,
        &input_q8k,
        &mut output_buf,
        hidden_size,
        hidden_size,
        1,
        100,
    );

    let gate_up_time = time_gemv(
        "Gate/Up (2x4864x896)",
        &gate_up_weight,
        row_stride_hidden,
        &input_q8k,
        &mut output_buf,
        2 * intermediate_size,
        hidden_size,
        1,
        50,
    );

    let down_time = time_gemv(
        "Down projection",
        &down_weight,
        row_stride_intermediate,
        &input_q8k,
        &mut output_buf,
        hidden_size,
        intermediate_size,
        1,
        50,
    );

    let output_time = time_gemv(
        "Output projection",
        &output_weight,
        row_stride_hidden,
        &input_q8k,
        &mut output_buf,
        vocab_size,
        hidden_size,
        8,
        10,
    );

    // Total time per layer
    let layer_time = qkv_time + o_time + gate_up_time + down_time;
    let total_layer_time = layer_time * n_layers as f64;
    let total_time = total_layer_time + output_time;

    println!("\n=== Summary ===");
    println!("Layer GEMV time: {:.2} us", layer_time);
    println!(
        "All layers GEMV: {:.2} us ({:.2} ms)",
        total_layer_time,
        total_layer_time / 1000.0
    );
    println!(
        "Output projection: {:.2} us ({:.2} ms)",
        output_time,
        output_time / 1000.0
    );
    println!("Total GEMV: {:.2} ms", total_time / 1000.0);

    // Add quantization overhead
    let quant_per_layer = quant_time_ns * n_layers as f64;
    let total_quant_time = quant_per_layer / 1000.0; // us
    println!("\nQuantization overhead: {:.2} us", total_quant_time);

    let total_decode_time = total_time + total_quant_time;
    println!("Total decode time: {:.2} ms", total_decode_time / 1000.0);

    let throughput = 1000.0 / (total_decode_time / 1000.0);
    println!("\nEstimated throughput: {:.1} tok/s", throughput);

    // Compare with llama.cpp
    let llama_cpp_tps = 55.0;
    println!("\nllama.cpp single thread: ~{:.0} tok/s", llama_cpp_tps);
    if throughput >= llama_cpp_tps {
        println!("Ratio: {:.2}x faster", throughput / llama_cpp_tps);
    } else {
        println!("Ratio: {:.2}x slower", llama_cpp_tps / throughput);
    }
}

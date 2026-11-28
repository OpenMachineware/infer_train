// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

//! Quantization profiling tool

use infer_train::backend::arm::quant;
use infer_train::types::{BlockQ8_K, QK_K};
use std::time::Instant;

fn main() {
    let n_tokens = 512;
    let in_features = 1024; // hidden_size for Qwen3-0.6B
    let nb = (in_features + QK_K - 1) / QK_K;

    // Create random input
    let mut input = vec![0.0f32; n_tokens * in_features];
    for i in 0..input.len() {
        input[i] = ((i % 100) as f32 / 50.0) - 1.0;
    }

    let mut output = vec![
        BlockQ8_K { d: 0.0, qs: [0; QK_K], bsums: [0; 16] };
        n_tokens * nb
    ];

    // Warmup
    for _ in 0..3 {
        for t in 0..n_tokens {
            quant::quantize_q8_k(
                &input[t * in_features..(t + 1) * in_features],
                &mut output[t * nb..(t + 1) * nb],
            );
        }
    }

    // Measure sequential
    let start = Instant::now();
    for _ in 0..5 {
        for t in 0..n_tokens {
            quant::quantize_q8_k(
                &input[t * in_features..(t + 1) * in_features],
                &mut output[t * nb..(t + 1) * nb],
            );
        }
    }
    let seq_ms = start.elapsed().as_millis();

    println!("Quantization ({} tokens x {} features):", n_tokens, in_features);
    println!(
        "  Sequential: {} ms total, {:.2} ms per run",
        seq_ms,
        seq_ms as f64 / 5.0
    );
    println!(
        "  Per token: {:.2} us",
        (seq_ms as f64 / 5.0 / n_tokens as f64) * 1000.0
    );
}

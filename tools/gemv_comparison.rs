// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

//! Compare our GEMV performance with reference's approach
//! Focus on understanding the single-thread performance gap

use std::time::Instant;

#[cfg(target_arch = "aarch64")]
fn main() {
    use infer_train::backend::arm::vec_dot::vec_dot_q5_k_q8_k;
    use infer_train::types::{BlockQ5_K, BlockQ8_K, QK_K};

    println!("=== GEMV Performance Deep Dive ===\n");

    // Model dimensions
    let hidden_size = 896;
    let intermediate_size = 4864;
    let vocab_size = 151936;

    // Test GEMV sizes
    let test_cases = [
        ("Q/K/V projection", hidden_size, hidden_size),
        ("O projection", hidden_size, hidden_size),
        ("Gate projection", hidden_size, intermediate_size),
        ("Down projection", intermediate_size, hidden_size),
        ("Output projection", hidden_size, vocab_size),
    ];

    let warmup_reps = 10;
    let bench_reps = 100; // Reduced for large output projection

    println!("=== GEMV Timing Comparison ===");
    println!(
        "{:<20} {:>8} {:>8} {:>12} {:>12} {:>12}",
        "Operation", "K", "N", "Time (us)", "GOPS", "ns/row"
    );
    println!("{}", "-".repeat(75));

    let mut total_gops = 0.0;
    let mut total_time_us = 0.0;

    for (name, k, n) in &test_cases {
        let nb = k / QK_K;
        let n_blocks_per_row = nb;

        // Create weight matrix (N rows, each K elements = nb blocks)
        let weights: Vec<Vec<BlockQ5_K>> = (0..*n)
            .map(|row| {
                (0..nb)
                    .map(|i| {
                        let mut qs = [0u8; 128];
                        let mut qh = [0u8; 32];
                        for j in 0..128 {
                            qs[j] = ((row + i + j) % 256) as u8;
                        }
                        for j in 0..32 {
                            qh[j] = ((row + i + j) % 256) as u8;
                        }
                        BlockQ5_K {
                            d: half::f16::to_bits(half::f16::from_f32(1.0)),
                            dmin: half::f16::to_bits(half::f16::from_f32(0.0)),
                            scales: [8u8; 12],
                            qh,
                            qs,
                        }
                    })
                    .collect()
            })
            .collect();

        // Create input (K elements = nb blocks)
        let input: Vec<BlockQ8_K> = (0..nb)
            .map(|i| {
                let mut qs = [1i8; 256];
                let mut bsums = [16i16; 16];
                for j in 0..256 {
                    qs[j] = ((i + j) % 127) as i8;
                }
                BlockQ8_K { d: 1.0, qs, bsums }
            })
            .collect();

        // Warmup
        let mut output = vec![0.0f32; *n];
        for _ in 0..warmup_reps {
            for row in 0..*n {
                output[row] = vec_dot_q5_k_q8_k(&weights[row], &input);
            }
        }

        // Benchmark
        let start = Instant::now();
        for _ in 0..bench_reps {
            for row in 0..*n {
                output[row] = vec_dot_q5_k_q8_k(&weights[row], &input);
            }
        }
        let elapsed_us = start.elapsed().as_micros() as f64;
        let avg_us = elapsed_us / bench_reps as f64;

        // Calculate GOPS
        let ops = *n as f64 * *k as f64 * 2.0; // multiply-add
        let gops = ops / (avg_us * 1e-6) / 1e9;
        let ns_per_row = avg_us * 1000.0 / *n as f64;

        println!(
            "{:<20} {:>8} {:>8} {:>12.2} {:>12.2} {:>12.2}",
            name, k, n, avg_us, gops, ns_per_row
        );

        // Accumulate for total
        let layer_ops = ops * 28.0; // 28 layers for first 4 operations
        if *n != vocab_size {
            total_gops += layer_ops / (avg_us * 1e-6) / 1e9;
            total_time_us += avg_us * 28.0;
        } else {
            total_gops += gops;
            total_time_us += avg_us;
        }
    }

    println!();
    println!("=== Estimated Model Performance ===");
    println!("Total GEMV time: {:.2} ms", total_time_us / 1000.0);
    println!("Average GOPS: {:.2}", total_gops / 29.0); // 28 layers + 1 output proj

    let tokens_per_sec = 1000.0 / (total_time_us / 1000.0);
    println!("Estimated throughput: {:.1} tok/s", tokens_per_sec);

    println!();
    println!("=== Comparison with reference ===");
    println!("reference single thread: ~55 tok/s");
    println!("Our estimate: {:.1} tok/s", tokens_per_sec);
    println!("Gap: {:.1}x slower", 55.0 / tokens_per_sec);

    println!();
    println!("=== Optimization Targets ===");
    println!(
        "1. Output projection: {:.1}% of total time",
        (hidden_size * vocab_size) as f64
            / ((hidden_size * hidden_size * 4
                + hidden_size * intermediate_size * 2
                + intermediate_size * hidden_size)
                * 28
                + hidden_size * vocab_size) as f64
            * 100.0
    );
    println!(
        "2. Gate/Up projection: {:.1}% of layer time",
        (2 * hidden_size * intermediate_size) as f64
            / (hidden_size * hidden_size * 4
                + hidden_size * intermediate_size * 2
                + intermediate_size * hidden_size) as f64
            * 100.0
    );
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

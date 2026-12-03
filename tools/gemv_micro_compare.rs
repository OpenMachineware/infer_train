// Direct GEMV comparison: our implementation vs llama.cpp style loop
// Eliminate measurement overhead

use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::vec_dot::*;
#[cfg(target_arch = "aarch64")]
use infer_train::types::*;

#[cfg(target_arch = "aarch64")]
fn main() {
    // Test sizes matching 0.6B gate_proj: 4864 rows, K=896 (3 blocks)
    let n_blocks = 3;
    let n_rows = 4864;
    let reps = 100;

    println!("=== GEMV Micro Comparison ===");
    println!("n_blocks: {}, n_rows: {}, reps: {}", n_blocks, n_rows, reps);

    // Create contiguous weights
    let mut weights: Vec<BlockQ5_K> = Vec::with_capacity(n_rows * n_blocks);
    for row in 0..n_rows {
        for i in 0..n_blocks {
            let mut qs = [0u8; 128];
            for j in 0..128 {
                qs[j] = ((row * 128 + i * 128 + j) % 256) as u8;
            }
            let mut qh = [0u8; 32];
            for j in 0..32 {
                qh[j] = ((row * 32 + i * 32 + j) % 256) as u8;
            }
            let mut scales = [0u8; 12];
            for j in 0..12 {
                scales[j] = ((row * 12 + i * 12 + j) % 64) as u8;
            }
            weights.push(BlockQ5_K {
                d: half::f16::to_bits(half::f16::from_f32(0.5)),
                dmin: half::f16::to_bits(half::f16::from_f32(0.01)),
                scales,
                qh,
                qs,
            });
        }
    }

    // Create input
    let input: Vec<BlockQ8_K> = (0..n_blocks)
        .map(|i| {
            let mut y_qs = [0i8; 256];
            for j in 0..256 {
                y_qs[j] = ((i * 256 + j) % 127) as i8;
            }
            BlockQ8_K { d: 0.3, qs: y_qs, bsums: [0i16; 16] }
        })
        .collect();

    let mut output = vec![0.0f32; n_rows];

    // Warmup
    for _ in 0..10 {
        for row in 0..n_rows {
            unsafe {
                output[row] = vec_dot_q5_k_q8_k_raw(
                    weights.as_ptr().add(row * n_blocks) as *const u8,
                    input.as_ptr() as *const u8,
                    n_blocks,
                );
            }
        }
    }

    // Measure individual components
    println!("\n--- Component Analysis ---");

    // 1. Just the loop overhead (no vec_dot)
    let start = Instant::now();
    for _ in 0..reps {
        for row in 0..n_rows {
            output[row] = row as f32; // Minimal operation
        }
    }
    let loop_only_us = start.elapsed().as_secs_f64() * 1e6 / reps as f64;
    println!("Loop overhead (no vec_dot): {:.2} us", loop_only_us);

    // 2. Full GEMV
    let start = Instant::now();
    for _ in 0..reps {
        for row in 0..n_rows {
            unsafe {
                output[row] = vec_dot_q5_k_q8_k_raw(
                    weights.as_ptr().add(row * n_blocks) as *const u8,
                    input.as_ptr() as *const u8,
                    n_blocks,
                );
            }
        }
    }
    let full_gemv_us = start.elapsed().as_secs_f64() * 1e6 / reps as f64;
    println!("Full GEMV: {:.2} us", full_gemv_us);

    // 3. Estimated vec_dot time per row
    let vec_dot_time = (full_gemv_us - loop_only_us) / n_rows as f64;
    println!("Estimated vec_dot per row: {:.4} us", vec_dot_time);
    println!("Estimated vec_dot per row: {:.2} ns", vec_dot_time * 1000.0);

    // 4. Expected vs llama.cpp
    // llama.cpp: 147us for 4864 rows with K=896
    // Expected vec_dot time: 147us / 4864 = 30.2 ns per row
    println!("\n--- Comparison ---");
    println!("Our GEMV: {:.2} us", full_gemv_us);
    println!("llama.cpp GEMV: 147.0 us (reference)");
    println!("Difference: {:.1}%", (full_gemv_us - 147.0) / 147.0 * 100.0);

    // Prevent optimization
    if output.iter().sum::<f32>() > 1e30 {
        println!("{:?}", output);
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

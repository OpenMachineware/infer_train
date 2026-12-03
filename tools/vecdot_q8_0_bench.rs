// Benchmark for Q8_0 x Q8_0 vec_dot performance
// Tests SIMD optimization effectiveness

use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::vec_dot::*;
#[cfg(target_arch = "aarch64")]
use infer_train::types::*;

#[cfg(target_arch = "aarch64")]
fn bench_vec_dot_q8_0(n_blocks: usize, reps: usize) -> f64 {
    // Create test data
    let x: Vec<BlockQ8_0> = (0..n_blocks)
        .map(|i| {
            let mut qs = [0i8; 32];
            for j in 0..32 {
                qs[j] = ((i * 32 + j) % 127) as i8;
            }
            BlockQ8_0 { d: half::f16::to_bits(half::f16::from_f32(0.5)), qs }
        })
        .collect();

    let y: Vec<BlockQ8_0> = (0..n_blocks)
        .map(|i| {
            let mut qs = [0i8; 32];
            for j in 0..32 {
                qs[j] = ((i * 32 + j + 64) % 127) as i8;
            }
            BlockQ8_0 { d: half::f16::to_bits(half::f16::from_f32(0.3)), qs }
        })
        .collect();

    // Warmup
    let mut sum = 0.0f32;
    for _ in 0..100 {
        sum += vec_dot_q8_0(&x, &y);
    }

    // Benchmark
    let start = Instant::now();
    for _ in 0..reps {
        sum += vec_dot_q8_0(&x, &y);
    }
    let elapsed = start.elapsed().as_secs_f64();

    if sum > 1e30 {
        println!("{}", sum);
    }

    elapsed / reps as f64 * 1e6 // microseconds per call
}

fn main() {
    println!("=== Q8_0 x Q8_0 vec_dot Benchmark ===");

    #[cfg(target_arch = "aarch64")]
    {
        // Test with different block counts (simulating different KV lengths)
        let test_sizes = [4, 16, 64, 256];

        for n_blocks in test_sizes {
            let k = n_blocks * 32;
            let time_us = bench_vec_dot_q8_0(n_blocks, 10000);
            let ns_per_elem = time_us * 1000.0 / k as f64;

            println!("\nn_blocks: {}, K = {} elements", n_blocks, k);
            println!("  Time: {:.3} us", time_us);
            println!("  ns/elem: {:.2}", ns_per_elem);
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        println!("This benchmark only runs on aarch64");
    }
}

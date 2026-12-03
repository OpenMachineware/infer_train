// Micro benchmark for single vec_dot call
// Isolate the kernel performance from GEMV overhead

use clap::Parser;
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::vec_dot::*;
#[cfg(target_arch = "aarch64")]
use infer_train::types::*;

#[derive(Parser)]
struct Args {
    /// Number of blocks
    #[arg(short, long, default_value = "4")]
    n_blocks: usize,
    /// Number of repetitions
    #[arg(short, long, default_value = "10000")]
    reps: usize,
}

#[cfg(target_arch = "aarch64")]
fn bench_single_vec_dot_q5_k(n_blocks: usize, reps: usize) -> f64 {
    // Create a single row of weights and input
    let weights: Vec<BlockQ5_K> = (0..n_blocks)
        .map(|i| {
            let mut qs = [0u8; 128];
            for j in 0..128 {
                qs[j] = ((i * 128 + j) % 256) as u8;
            }
            let mut qh = [0u8; 32];
            for j in 0..32 {
                qh[j] = ((i * 32 + j) % 256) as u8;
            }
            let mut scales = [0u8; 12];
            for j in 0..12 {
                scales[j] = ((i * 12 + j) % 64) as u8;
            }
            BlockQ5_K {
                d: half::f16::to_bits(half::f16::from_f32(0.5)),
                dmin: half::f16::to_bits(half::f16::from_f32(0.01)),
                scales,
                qh,
                qs,
            }
        })
        .collect();

    let input: Vec<BlockQ8_K> = (0..n_blocks)
        .map(|i| {
            let mut y_qs = [0i8; 256];
            for j in 0..256 {
                y_qs[j] = ((i * 256 + j) % 127) as i8;
            }
            BlockQ8_K { d: 0.3, qs: y_qs, bsums: [0i16; 16] }
        })
        .collect();

    // Warmup
    let mut sum = 0.0f32;
    for _ in 0..100 {
        sum += unsafe {
            vec_dot_q5_k_q8_k_raw(
                weights.as_ptr() as *const u8,
                input.as_ptr() as *const u8,
                n_blocks,
            )
        };
    }

    // Benchmark
    let start = Instant::now();
    for _ in 0..reps {
        sum += unsafe {
            vec_dot_q5_k_q8_k_raw(
                weights.as_ptr() as *const u8,
                input.as_ptr() as *const u8,
                n_blocks,
            )
        };
    }
    let elapsed = start.elapsed().as_secs_f64();

    if sum > 1e30 {
        println!("{}", sum);
    }

    elapsed / reps as f64 * 1e6 // microseconds per call
}

fn main() {
    let args = Args::parse();

    println!("=== vec_dot Micro Benchmark ===");
    println!(
        "n_blocks: {} (K = {} elements)",
        args.n_blocks,
        args.n_blocks * 256
    );
    println!("reps: {}", args.reps);
    println!();

    #[cfg(target_arch = "aarch64")]
    {
        let time_us = bench_single_vec_dot_q5_k(args.n_blocks, args.reps);
        let k = args.n_blocks * 256;
        let ns_per_elem = time_us * 1000.0 / k as f64;

        println!("Q5_K x Q8_K vec_dot:");
        println!("  Time: {:.3} us", time_us);
        println!("  K: {} elements", k);
        println!("  ns/elem: {:.2}", ns_per_elem);
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        println!("This benchmark only runs on aarch64");
    }
}

// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

//! GEMV performance benchmark tool
//! Compares each vec_dot kernel against llama.cpp baseline

use clap::Parser;
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

#[derive(Parser, Debug)]
#[command(name = "infer-train-gemv-bench")]
struct Args {
    /// Number of blocks (K dimension / block_size)
    #[arg(short = 'k', long, default_value = "64")]
    n_blocks: usize,

    /// Number of output rows (for GEMV)
    #[arg(short = 'n', long, default_value = "1024")]
    n_rows: usize,

    /// Number of repetitions
    #[arg(short = 'r', long, default_value = "100")]
    reps: usize,
}

#[cfg(target_arch = "aarch64")]
fn bench_vec_dot_q4_0(n_blocks: usize, reps: usize) -> f64 {
    use infer_train::backend::arm::vec_dot::vec_dot_q4_0_q8_0;
    use infer_train::types::{BlockQ4_0, BlockQ8_0, QK4_0, QK8_0};

    // Create random-ish test data
    let mut x: Vec<BlockQ4_0> = Vec::with_capacity(n_blocks);
    let mut y: Vec<BlockQ8_0> = Vec::with_capacity(n_blocks);

    for i in 0..n_blocks {
        let mut qs = [0u8; 16];
        for j in 0..16 {
            qs[j] = ((i * 16 + j) % 256) as u8;
        }
        x.push(BlockQ4_0 {
            d: half::f16::to_bits(half::f16::from_f32(0.5)),
            qs,
        });

        let mut y_qs = [0i8; 32];
        for j in 0..32 {
            y_qs[j] = ((i * 32 + j) % 127) as i8;
        }
        y.push(BlockQ8_0 {
            d: half::f16::to_bits(half::f16::from_f32(0.3)),
            qs: y_qs,
        });
    }

    // Warmup
    let mut sum = 0.0f32;
    for _ in 0..10 {
        sum += vec_dot_q4_0_q8_0(&x, &y);
    }

    // Benchmark
    let start = Instant::now();
    for _ in 0..reps {
        sum += vec_dot_q4_0_q8_0(&x, &y);
    }
    let elapsed = start.elapsed().as_secs_f64();

    // Prevent optimization
    if sum > 1e30 {
        println!("{}", sum);
    }

    elapsed / reps as f64 * 1e6 // microseconds per call
}

#[cfg(target_arch = "aarch64")]
fn bench_vec_dot_q4_k(n_blocks: usize, reps: usize) -> f64 {
    use infer_train::backend::arm::vec_dot::vec_dot_q4_k_q8_k;
    use infer_train::types::{BlockQ4_K, BlockQ8_K, QK_K};

    let mut x: Vec<BlockQ4_K> = Vec::with_capacity(n_blocks);
    let mut y: Vec<BlockQ8_K> = Vec::with_capacity(n_blocks);

    for i in 0..n_blocks {
        let mut qs = [0u8; 128];
        for j in 0..128 {
            qs[j] = ((i * 128 + j) % 256) as u8;
        }
        let mut scales = [0u8; 12];
        for j in 0..12 {
            scales[j] = ((i * 12 + j) % 64) as u8;
        }
        x.push(BlockQ4_K {
            d: half::f16::to_bits(half::f16::from_f32(0.5)),
            dmin: half::f16::to_bits(half::f16::from_f32(0.01)),
            scales,
            qs,
        });

        let mut y_qs = [0i8; 256];
        for j in 0..256 {
            y_qs[j] = ((i * 256 + j) % 127) as i8;
        }
        let mut bsums = [0i16; 16];
        for j in 0..16 {
            bsums[j] = ((i * 16 + j) % 256) as i16;
        }
        y.push(BlockQ8_K { d: 0.3, qs: y_qs, bsums });
    }

    // Warmup
    let mut sum = 0.0f32;
    for _ in 0..10 {
        sum += vec_dot_q4_k_q8_k(&x, &y);
    }

    // Benchmark
    let start = Instant::now();
    for _ in 0..reps {
        sum += vec_dot_q4_k_q8_k(&x, &y);
    }
    let elapsed = start.elapsed().as_secs_f64();

    if sum > 1e30 {
        println!("{}", sum);
    }

    elapsed / reps as f64 * 1e6
}

#[cfg(target_arch = "aarch64")]
fn bench_vec_dot_q5_k(n_blocks: usize, reps: usize) -> f64 {
    use infer_train::backend::arm::vec_dot::vec_dot_q5_k_q8_k;
    use infer_train::types::{BlockQ5_K, BlockQ8_K, QK_K};

    let mut x: Vec<BlockQ5_K> = Vec::with_capacity(n_blocks);
    let mut y: Vec<BlockQ8_K> = Vec::with_capacity(n_blocks);

    for i in 0..n_blocks {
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
        x.push(BlockQ5_K {
            d: half::f16::to_bits(half::f16::from_f32(0.5)),
            dmin: half::f16::to_bits(half::f16::from_f32(0.01)),
            scales,
            qh,
            qs,
        });

        let mut y_qs = [0i8; 256];
        for j in 0..256 {
            y_qs[j] = ((i * 256 + j) % 127) as i8;
        }
        let mut bsums = [0i16; 16];
        for j in 0..16 {
            bsums[j] = ((i * 16 + j) % 256) as i16;
        }
        y.push(BlockQ8_K { d: 0.3, qs: y_qs, bsums });
    }

    // Warmup
    let mut sum = 0.0f32;
    for _ in 0..10 {
        sum += vec_dot_q5_k_q8_k(&x, &y);
    }

    // Benchmark
    let start = Instant::now();
    for _ in 0..reps {
        sum += vec_dot_q5_k_q8_k(&x, &y);
    }
    let elapsed = start.elapsed().as_secs_f64();

    if sum > 1e30 {
        println!("{}", sum);
    }

    elapsed / reps as f64 * 1e6
}

#[cfg(target_arch = "aarch64")]
fn bench_vec_dot_q6_k(n_blocks: usize, reps: usize) -> f64 {
    use infer_train::backend::arm::vec_dot::vec_dot_q6_k_q8_k;
    use infer_train::types::{BlockQ6_K, BlockQ8_K, QK_K};

    let mut x: Vec<BlockQ6_K> = Vec::with_capacity(n_blocks);
    let mut y: Vec<BlockQ8_K> = Vec::with_capacity(n_blocks);

    for i in 0..n_blocks {
        let mut ql = [0u8; 128];
        for j in 0..128 {
            ql[j] = ((i * 128 + j) % 256) as u8;
        }
        let mut qh = [0u8; 64];
        for j in 0..64 {
            qh[j] = ((i * 64 + j) % 256) as u8;
        }
        let mut scales = [0i8; 16];
        for j in 0..16 {
            scales[j] = ((i * 16 + j) % 64) as i8;
        }
        x.push(BlockQ6_K {
            ql,
            qh,
            scales,
            d: half::f16::to_bits(half::f16::from_f32(0.5)),
        });

        let mut y_qs = [0i8; 256];
        for j in 0..256 {
            y_qs[j] = ((i * 256 + j) % 127) as i8;
        }
        let mut bsums = [0i16; 16];
        for j in 0..16 {
            bsums[j] = ((i * 16 + j) % 256) as i16;
        }
        y.push(BlockQ8_K { d: 0.3, qs: y_qs, bsums });
    }

    // Warmup
    let mut sum = 0.0f32;
    for _ in 0..10 {
        sum += vec_dot_q6_k_q8_k(&x, &y);
    }

    // Benchmark
    let start = Instant::now();
    for _ in 0..reps {
        sum += vec_dot_q6_k_q8_k(&x, &y);
    }
    let elapsed = start.elapsed().as_secs_f64();

    if sum > 1e30 {
        println!("{}", sum);
    }

    elapsed / reps as f64 * 1e6
}

#[cfg(target_arch = "aarch64")]
fn bench_gemv_q5_k(n_blocks: usize, n_rows: usize, reps: usize) -> f64 {
    use infer_train::backend::arm::vec_dot::vec_dot_q5_k_q8_k;
    use infer_train::types::{BlockQ5_K, BlockQ8_K, QK_K};

    // Create weights (n_rows columns, each n_blocks * QK_K elements)
    let weights: Vec<Vec<BlockQ5_K>> = (0..n_rows)
        .map(|row| {
            (0..n_blocks)
                .map(|i| {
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
                    BlockQ5_K {
                        d: half::f16::to_bits(half::f16::from_f32(0.5)),
                        dmin: half::f16::to_bits(half::f16::from_f32(0.01)),
                        scales,
                        qh,
                        qs,
                    }
                })
                .collect()
        })
        .collect();

    // Create input (single column, n_blocks * QK_K elements)
    let input: Vec<BlockQ8_K> = (0..n_blocks)
        .map(|i| {
            let mut y_qs = [0i8; 256];
            for j in 0..256 {
                y_qs[j] = ((i * 256 + j) % 127) as i8;
            }
            let mut bsums = [0i16; 16];
            for j in 0..16 {
                bsums[j] = ((i * 16 + j) % 256) as i16;
            }
            BlockQ8_K { d: 0.3, qs: y_qs, bsums }
        })
        .collect();

    // Warmup
    let mut output = vec![0.0f32; n_rows];
    for _ in 0..5 {
        for row in 0..n_rows {
            output[row] = vec_dot_q5_k_q8_k(&weights[row], &input);
        }
    }

    // Benchmark
    let start = Instant::now();
    for _ in 0..reps {
        for row in 0..n_rows {
            output[row] = vec_dot_q5_k_q8_k(&weights[row], &input);
        }
    }
    let elapsed = start.elapsed().as_secs_f64();

    elapsed / reps as f64 * 1e3 // ms per GEMV
}

fn main() {
    let args = Args::parse();

    println!("=== GEMV Performance Benchmark ===");
    println!(
        "n_blocks: {} (K = {} for Q4_0, {} for Q_K)",
        args.n_blocks,
        args.n_blocks * 32,  // QK4_0 = 32
        args.n_blocks * 256  // QK_K = 256
    );
    println!("n_rows: {}", args.n_rows);
    println!("reps: {}", args.reps);
    println!();

    #[cfg(target_arch = "aarch64")]
    {
        println!("=== vec_dot kernels (single call) ===");
        println!(
            "{:<15} {:>12} {:>12} {:>12}",
            "Kernel", "Time (us)", "Elements", "ns/elem"
        );
        println!("{}", "-".repeat(55));

        let t = bench_vec_dot_q4_0(args.n_blocks, args.reps);
        let k = args.n_blocks * 32;
        println!(
            "{:<15} {:>12.3} {:>12} {:>12.2}",
            "Q4_0 x Q8_0",
            t,
            k,
            t * 1000.0 / k as f64
        );

        let t = bench_vec_dot_q4_k(args.n_blocks, args.reps);
        let k = args.n_blocks * 256;
        println!(
            "{:<15} {:>12.3} {:>12} {:>12.2}",
            "Q4_K x Q8_K",
            t,
            k,
            t * 1000.0 / k as f64
        );

        let t = bench_vec_dot_q5_k(args.n_blocks, args.reps);
        println!(
            "{:<15} {:>12.3} {:>12} {:>12.2}",
            "Q5_K x Q8_K",
            t,
            k,
            t * 1000.0 / k as f64
        );

        let t = bench_vec_dot_q6_k(args.n_blocks, args.reps);
        println!(
            "{:<15} {:>12.3} {:>12} {:>12.2}",
            "Q6_K x Q8_K",
            t,
            k,
            t * 1000.0 / k as f64
        );

        println!();
        println!("=== GEMV (n_rows x K) ===");
        println!(
            "{:<20} {:>12} {:>15}",
            "Operation", "Time (ms)", "Throughput"
        );
        println!("{}", "-".repeat(50));

        let t = bench_gemv_q5_k(args.n_blocks, args.n_rows, args.reps);
        let k = args.n_blocks * 256;
        let ops = args.n_rows as f64 * k as f64 * 2.0; // multiply-add
        let gops = ops / (t * 1e-3) / 1e9;
        println!(
            "{:<20} {:>12.3} {:>14.2} GOPS",
            format!("Q5_K GEMV {}x{}", args.n_rows, k),
            t,
            gops
        );

        // Output projection benchmark (151936 rows)
        println!();
        println!("=== Output Projection Simulation (vocab_size rows) ===");
        let t = bench_gemv_q5_k(args.n_blocks, 151936, 10);
        let ops = 151936.0 * k as f64 * 2.0;
        let gops = ops / (t * 1e-3) / 1e9;
        println!(
            "{:<20} {:>12.3} {:>14.2} GOPS",
            format!("Q5_K GEMV 151936x{}", k),
            t,
            gops
        );
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        println!("This benchmark only runs on aarch64");
    }
}

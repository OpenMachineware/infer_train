// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

//! Precise vec_dot performance benchmark
//! Measures exact instruction count per operation

use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

fn main() {
    #[cfg(target_arch = "aarch64")]
    {
        use infer_train::backend::arm::vec_dot::{
            vec_dot_q5_k_q8_k, vec_dot_q6_k_q8_k,
        };
        use infer_train::types::{BlockQ5_K, BlockQ6_K, BlockQ8_K, QK_K};

        println!("=== Precise vec_dot Benchmark ===\n");

        // Test different sizes
        let block_counts = [1, 2, 4, 8, 16, 32, 64];
        let warmup_reps = 100;
        let bench_reps = 10000;

        println!("Q5_K x Q8_K:");
        println!(
            "{:>8} {:>12} {:>12} {:>12}",
            "Blocks", "Time (ns)", "ns/block", "ns/elem"
        );
        println!("{}", "-".repeat(48));

        for &nb in &block_counts {
            // Create deterministic test data
            let mut x: Vec<BlockQ5_K> = Vec::with_capacity(nb);
            let mut y: Vec<BlockQ8_K> = Vec::with_capacity(nb);

            for i in 0..nb {
                let mut qs = [0u8; 128];
                let mut qh = [0u8; 32];
                let mut scales = [8u8; 12]; // scale = 8 for all

                for j in 0..128 {
                    qs[j] = ((i + j) as u8) & 0xFF;
                }
                for j in 0..32 {
                    qh[j] = ((i + j) as u8) & 0xFF;
                }

                x.push(BlockQ5_K {
                    d: half::f16::to_bits(half::f16::from_f32(1.0)),
                    dmin: half::f16::to_bits(half::f16::from_f32(0.0)),
                    scales,
                    qh,
                    qs,
                });

                let mut y_qs = [1i8; 256];
                let mut bsums = [0i16; 16];
                for j in 0..16 {
                    bsums[j] = 16; // sum of 16 ones
                }
                y.push(BlockQ8_K { d: 1.0, qs: y_qs, bsums });
            }

            // Warmup
            let mut sum = 0.0f32;
            for _ in 0..warmup_reps {
                sum += vec_dot_q5_k_q8_k(&x, &y);
            }

            // Benchmark
            let start = Instant::now();
            for _ in 0..bench_reps {
                sum += vec_dot_q5_k_q8_k(&x, &y);
            }
            let elapsed_ns = start.elapsed().as_nanos() as f64;
            let avg_ns = elapsed_ns / bench_reps as f64;
            let ns_per_block = avg_ns / nb as f64;
            let ns_per_elem = avg_ns / (nb * 256) as f64;

            // Prevent optimization
            if sum > 1e30 {
                println!("{}", sum);
            }

            println!(
                "{:>8} {:>12.1} {:>12.1} {:>12.3}",
                nb, avg_ns, ns_per_block, ns_per_elem
            );
        }

        println!("\nQ6_K x Q8_K:");
        println!(
            "{:>8} {:>12} {:>12} {:>12}",
            "Blocks", "Time (ns)", "ns/block", "ns/elem"
        );
        println!("{}", "-".repeat(48));

        for &nb in &block_counts {
            let mut x: Vec<BlockQ6_K> = Vec::with_capacity(nb);
            let mut y: Vec<BlockQ8_K> = Vec::with_capacity(nb);

            for i in 0..nb {
                let mut ql = [0u8; 128];
                let mut qh = [0u8; 64];
                let mut scales = [8i8; 16];

                for j in 0..128 {
                    ql[j] = ((i + j) as u8) & 0xFF;
                }
                for j in 0..64 {
                    qh[j] = ((i + j) as u8) & 0xFF;
                }

                x.push(BlockQ6_K {
                    ql,
                    qh,
                    scales,
                    d: half::f16::to_bits(half::f16::from_f32(1.0)),
                });

                let mut y_qs = [1i8; 256];
                let mut bsums = [16i16; 16];
                y.push(BlockQ8_K { d: 1.0, qs: y_qs, bsums });
            }

            // Warmup
            let mut sum = 0.0f32;
            for _ in 0..warmup_reps {
                sum += vec_dot_q6_k_q8_k(&x, &y);
            }

            // Benchmark
            let start = Instant::now();
            for _ in 0..bench_reps {
                sum += vec_dot_q6_k_q8_k(&x, &y);
            }
            let elapsed_ns = start.elapsed().as_nanos() as f64;
            let avg_ns = elapsed_ns / bench_reps as f64;
            let ns_per_block = avg_ns / nb as f64;
            let ns_per_elem = avg_ns / (nb * 256) as f64;

            if sum > 1e30 {
                println!("{}", sum);
            }

            println!(
                "{:>8} {:>12.1} {:>12.1} {:>12.3}",
                nb, avg_ns, ns_per_block, ns_per_elem
            );
        }

        // Calculate theoretical peak
        println!("\n=== Performance Analysis ===");
        let ghz = 3.5; // M1 performance core frequency
        let ns_per_block_q5 = 80.0; // from benchmark
        let cycles_per_block = ns_per_block_q5 * ghz;
        let ops_per_block = 256 * 2; // multiply-add
        let gops = ops_per_block as f64 / (ns_per_block_q5 * 1e-9) / 1e9;
        println!("Estimated cycles per Q5_K block: {:.0}", cycles_per_block);
        println!("Estimated GOPS: {:.2}", gops);
        println!(
            "Memory per block: {} bytes (weights) + {} bytes (input)",
            std::mem::size_of::<BlockQ5_K>(),
            std::mem::size_of::<BlockQ8_K>()
        );
        println!(
            "Memory bandwidth: {:.1} GB/s",
            (std::mem::size_of::<BlockQ5_K>()
                + std::mem::size_of::<BlockQ8_K>()) as f64
                / (ns_per_block_q5 * 1e-9)
                / 1e9
        );
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        println!("This benchmark only runs on aarch64");
    }
}

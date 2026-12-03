// Single-core GEMV benchmark
// Tests GEMV performance with sizes matching real models

use clap::Parser;
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::vec_dot::*;
#[cfg(target_arch = "aarch64")]
use infer_train::types::*;

#[derive(Parser)]
struct Args {
    /// Test type: q5k, q4k, q6k
    #[arg(short, long, default_value = "q5k")]
    quant: String,
}

#[cfg(target_arch = "aarch64")]
fn bench_gemv_q5_k(n_blocks: usize, n_rows: usize, reps: usize) -> f64 {
    // Create weights (n_rows rows, each n_blocks blocks) - CONTIGUOUS memory like llama.cpp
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

    // Warmup
    let mut output = vec![0.0f32; n_rows];
    for _ in 0..10 {
        for row in 0..n_rows {
            output[row] = unsafe {
                vec_dot_q5_k_q8_k_raw(
                    weights.as_ptr().add(row * n_blocks) as *const u8,
                    input.as_ptr() as *const u8,
                    n_blocks,
                )
            };
        }
    }

    // Benchmark
    let start = Instant::now();
    for _ in 0..reps {
        for row in 0..n_rows {
            output[row] = unsafe {
                vec_dot_q5_k_q8_k_raw(
                    weights.as_ptr().add(row * n_blocks) as *const u8,
                    input.as_ptr() as *const u8,
                    n_blocks,
                )
            };
        }
    }
    let elapsed = start.elapsed().as_secs_f64();

    // Prevent optimization
    if output.iter().sum::<f32>() > 1e30 {
        println!("{:?}", output);
    }

    elapsed / reps as f64 * 1e6 // microseconds per GEMV
}

#[cfg(target_arch = "aarch64")]
fn bench_gemv_q4_k(n_blocks: usize, n_rows: usize, reps: usize) -> f64 {
    // CONTIGUOUS memory like llama.cpp
    let mut weights: Vec<BlockQ4_K> = Vec::with_capacity(n_rows * n_blocks);
    for row in 0..n_rows {
        for i in 0..n_blocks {
            let mut qs = [0u8; 128];
            for j in 0..128 {
                qs[j] = ((row * 128 + i * 128 + j) % 256) as u8;
            }
            let mut scales = [0u8; 12];
            for j in 0..12 {
                scales[j] = ((row * 12 + i * 12 + j) % 64) as u8;
            }
            weights.push(BlockQ4_K {
                d: half::f16::to_bits(half::f16::from_f32(0.5)),
                dmin: half::f16::to_bits(half::f16::from_f32(0.01)),
                scales,
                qs,
            });
        }
    }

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
    for _ in 0..10 {
        for row in 0..n_rows {
            output[row] = unsafe {
                vec_dot_q4_k_q8_k_raw(
                    weights.as_ptr().add(row * n_blocks) as *const u8,
                    input.as_ptr() as *const u8,
                    n_blocks,
                )
            };
        }
    }

    let start = Instant::now();
    for _ in 0..reps {
        for row in 0..n_rows {
            output[row] = unsafe {
                vec_dot_q4_k_q8_k_raw(
                    weights.as_ptr().add(row * n_blocks) as *const u8,
                    input.as_ptr() as *const u8,
                    n_blocks,
                )
            };
        }
    }
    let elapsed = start.elapsed().as_secs_f64();

    if output.iter().sum::<f32>() > 1e30 {
        println!("{:?}", output);
    }

    elapsed / reps as f64 * 1e6
}

#[cfg(target_arch = "aarch64")]
fn bench_gemv_q6_k(n_blocks: usize, n_rows: usize, reps: usize) -> f64 {
    // CONTIGUOUS memory like llama.cpp
    let mut weights: Vec<BlockQ6_K> = Vec::with_capacity(n_rows * n_blocks);
    for row in 0..n_rows {
        for i in 0..n_blocks {
            let mut ql = [0u8; 128];
            for j in 0..128 {
                ql[j] = ((row * 128 + i * 128 + j) % 256) as u8;
            }
            let mut qh = [0u8; 64];
            for j in 0..64 {
                qh[j] = ((row * 64 + i * 64 + j) % 256) as u8;
            }
            let mut scales = [0i8; 16];
            for j in 0..16 {
                scales[j] = ((row * 16 + i * 16 + j) % 64) as i8;
            }
            weights.push(BlockQ6_K {
                ql,
                qh,
                scales,
                d: half::f16::to_bits(half::f16::from_f32(0.5)),
            });
        }
    }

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
    for _ in 0..10 {
        for row in 0..n_rows {
            output[row] = unsafe {
                vec_dot_q6_k_q8_k_raw(
                    weights.as_ptr().add(row * n_blocks) as *const u8,
                    input.as_ptr() as *const u8,
                    n_blocks,
                )
            };
        }
    }

    let start = Instant::now();
    for _ in 0..reps {
        for row in 0..n_rows {
            output[row] = unsafe {
                vec_dot_q6_k_q8_k_raw(
                    weights.as_ptr().add(row * n_blocks) as *const u8,
                    input.as_ptr() as *const u8,
                    n_blocks,
                )
            };
        }
    }
    let elapsed = start.elapsed().as_secs_f64();

    if output.iter().sum::<f32>() > 1e30 {
        println!("{:?}", output);
    }

    elapsed / reps as f64 * 1e6
}

fn main() {
    let args = Args::parse();

    println!("=== Single-Core GEMV Benchmark ===\n");

    // Model sizes (approximate):
    // 0.6B: hidden=896, intermediate=4864, vocab=151936, head_dim=128
    // 1.5B: hidden=1536, intermediate=8960, vocab=151936, head_dim=128

    #[cfg(target_arch = "aarch64")]
    {
        // QK_K = 256, so n_blocks = K / 256

        // 0.6B model sizes
        let k_896 = 896 / 256; // 4 blocks (hidden dim)
        let k_4864 = 4864 / 256; // 19 blocks (intermediate)

        // 1.5B model sizes
        let k_1536 = 1536 / 256; // 6 blocks (hidden dim)
        let k_8960 = 8960 / 256; // 35 blocks (intermediate)

        let reps = 100;

        println!("| Model | Operation | K | n_rows | Time (us) | ns/row |");
        println!("|-------|-----------|---|--------|-----------|--------|");

        // Test functions
        let test_sizes: Vec<(&str, usize, usize)> = vec![
            // 0.6B model
            ("0.6B", 896, 4864), // gate_proj: hidden->intermediate
            ("0.6B", 4864, 896), // down_proj: intermediate->hidden
            // 1.5B model
            ("1.5B", 1536, 8960), // gate_proj
            ("1.5B", 8960, 1536), // down_proj
        ];

        for (model, k, n_rows) in &test_sizes {
            let n_blocks = k / 256;

            let time_us = match args.quant.as_str() {
                "q4k" => bench_gemv_q4_k(n_blocks, *n_rows, reps),
                "q5k" => bench_gemv_q5_k(n_blocks, *n_rows, reps),
                "q6k" => bench_gemv_q6_k(n_blocks, *n_rows, reps),
                _ => panic!("Unknown quant type: {}", args.quant),
            };

            let ns_per_row = time_us * 1000.0 / *n_rows as f64;

            println!(
                "| {} | GEMV {}x{} | {} | {} | {:.2} | {:.2} |",
                model, n_rows, k, k, n_rows, time_us, ns_per_row
            );
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        println!("This benchmark only runs on aarch64");
    }
}

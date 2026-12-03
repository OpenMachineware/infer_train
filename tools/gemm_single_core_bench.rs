// Single-core GEMM benchmark (prefill scenario: batch > 16)
// Tests GEMM performance with real model dimensions

use clap::Parser;
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::gemm;
#[cfg(target_arch = "aarch64")]
use infer_train::types::{BlockQ5_K, BlockQ8_K, QK_K};

#[derive(Parser)]
struct Args {
    /// Number of tokens (batch size)
    #[arg(short, long, default_value = "512")]
    n_tokens: usize,
}

#[cfg(target_arch = "aarch64")]
fn bench_gemm_q5_k(
    out_features: usize,
    in_features: usize,
    n_tokens: usize,
    reps: usize,
) -> f64 {
    let nb = in_features / QK_K;

    // Create weights (out_features rows, each in_features elements)
    let mut weights: Vec<BlockQ5_K> = Vec::with_capacity(out_features * nb);
    for row in 0..out_features {
        for i in 0..nb {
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

    // Create input (n_tokens columns, each in_features elements)
    let mut input: Vec<BlockQ8_K> = Vec::with_capacity(n_tokens * nb);
    for t in 0..n_tokens {
        for i in 0..nb {
            let mut y_qs = [0i8; 256];
            for j in 0..256 {
                y_qs[j] = ((t * 256 + i * 256 + j) % 127) as i8;
            }
            input.push(BlockQ8_K { d: 0.3, qs: y_qs, bsums: [0i16; 16] });
        }
    }

    // Output
    let mut output = vec![0.0f32; n_tokens * out_features];

    // Warmup
    for _ in 0..5 {
        let _ = gemm::mul_mat_q5_k(
            unsafe {
                std::slice::from_raw_parts(
                    weights.as_ptr() as *const u8,
                    out_features * nb * std::mem::size_of::<BlockQ5_K>(),
                )
            },
            0,
            &input,
            &mut output,
            out_features,
            in_features,
            n_tokens,
            1, // Single thread
        );
    }

    // Benchmark
    let start = Instant::now();
    for _ in 0..reps {
        let _ = gemm::mul_mat_q5_k(
            unsafe {
                std::slice::from_raw_parts(
                    weights.as_ptr() as *const u8,
                    out_features * nb * std::mem::size_of::<BlockQ5_K>(),
                )
            },
            0,
            &input,
            &mut output,
            out_features,
            in_features,
            n_tokens,
            1, // Single thread
        );
    }
    let elapsed = start.elapsed().as_secs_f64();

    // Prevent optimization
    if output.iter().sum::<f32>() > 1e30 {
        println!("{:?}", output);
    }

    elapsed / reps as f64 * 1e3 // ms per GEMM
}

fn main() {
    let args = Args::parse();

    println!("=== Single-Core GEMM Benchmark (Prefill) ===\n");

    // Model sizes:
    // 0.6B: hidden=896, intermediate=4864
    // 1.5B: hidden=1536, intermediate=8960

    #[cfg(target_arch = "aarch64")]
    {
        let n_tokens = args.n_tokens;
        let reps = 10;

        println!("n_tokens: {} (batch size)", n_tokens);
        println!();

        println!("| Model | Operation | MxNxK | Time (ms) | GOPS |");
        println!("|-------|-----------|-------|-----------|------|");

        // Test sizes: gate_proj and down_proj for each model
        let tests: Vec<(&str, usize, usize)> = vec![
            // 0.6B model
            ("0.6B", 4864, 896), // gate_proj: hidden->intermediate
            ("0.6B", 896, 4864), // down_proj: intermediate->hidden
            // 1.5B model
            ("1.5B", 8960, 1536), // gate_proj
            ("1.5B", 1536, 8960), // down_proj
        ];

        for (model, out_features, in_features) in &tests {
            let time_ms =
                bench_gemm_q5_k(*out_features, *in_features, n_tokens, reps);

            // Calculate GOPS: M x N x K x 2 ops
            let m = *out_features;
            let n = n_tokens;
            let k = *in_features;
            let ops = m as f64 * n as f64 * k as f64 * 2.0;
            let gops = ops / (time_ms * 1e-3) / 1e9;

            println!(
                "| {} | GEMM {}x{}x{} | {}x{}x{} | {:.2} | {:.2} |",
                model,
                out_features,
                n_tokens,
                in_features,
                m,
                n,
                k,
                time_ms,
                gops
            );
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        println!("This benchmark only runs on aarch64");
    }
}

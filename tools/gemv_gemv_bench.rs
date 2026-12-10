// Micro-benchmark for GEMV and GEMM operations
// Compare our implementation with reference baseline

use clap::Parser;
use infer_train::backend::arm::gemm::mul_mat_q5_k;
use infer_train::backend::arm::gemv::gemv_q5_k_transposed;
use infer_train::backend::arm::quant::quantize_q8_k;
use infer_train::types::{BlockQ8_K, QK_K};
use std::time::Instant;

#[derive(Parser)]
struct Args {
    /// Matrix dimensions: M (output features)
    #[arg(long, default_value = "4096")]
    m: usize,
    /// Matrix dimensions: K (input features)
    #[arg(long, default_value = "4096")]
    k: usize,
    /// Batch size (1 for GEMV, >1 for GEMM)
    #[arg(long, default_value = "1")]
    batch: usize,
    /// Number of threads
    #[arg(long, default_value = "1")]
    threads: usize,
    /// Repetitions
    #[arg(long, default_value = "10")]
    reps: usize,
}

fn main() {
    let args = Args::parse();

    let nb = args.k / QK_K;
    let row_stride = nb * std::mem::size_of::<infer_train::types::BlockQ5_K>();

    // Create Q5_K weight matrix (M x K)
    let weight_size = args.m * row_stride;
    let mut weight_data = vec![0u8; weight_size];
    // Fill with pseudo-random data
    for i in 0..weight_data.len() {
        weight_data[i] = ((i * 7 + 13) % 256) as u8;
    }

    // Create quantized input
    let input_size = args.batch * args.k;
    let mut input_f32 = vec![0.0f32; input_size];
    for i in 0..input_size {
        input_f32[i] = ((i as f32 % 2.0) - 1.0) * 0.1;
    }

    let mut input_q8k: Vec<BlockQ8_K> =
        vec![unsafe { std::mem::zeroed() }; args.batch * nb];
    for t in 0..args.batch {
        quantize_q8_k(
            &input_f32[t * args.k..(t + 1) * args.k],
            &mut input_q8k[t * nb..(t + 1) * nb],
        );
    }

    let mut output = vec![0.0f32; args.batch * args.m];

    // Warmup
    for _ in 0..3 {
        if args.batch == 1 {
            unsafe {
                gemv_q5_k_transposed(
                    &weight_data,
                    row_stride,
                    &input_q8k,
                    &mut output,
                    args.m,
                    args.k,
                    args.threads,
                );
            }
        } else {
            output.fill(0.0);
            mul_mat_q5_k(
                &weight_data,
                row_stride,
                &input_q8k,
                &mut output,
                args.m,
                args.k,
                args.batch,
                args.threads,
            )
            .unwrap();
        }
    }

    // Benchmark
    let start = Instant::now();
    for _ in 0..args.reps {
        if args.batch == 1 {
            unsafe {
                gemv_q5_k_transposed(
                    &weight_data,
                    row_stride,
                    &input_q8k,
                    &mut output,
                    args.m,
                    args.k,
                    args.threads,
                );
            }
        } else {
            mul_mat_q5_k(
                &weight_data,
                row_stride,
                &input_q8k,
                &mut output,
                args.m,
                args.k,
                args.batch,
                args.threads,
            )
            .unwrap();
        }
    }
    let total_ms = start.elapsed().as_millis() as f64;
    let avg_ms = total_ms / args.reps as f64;

    // Calculate GFLOPS: 2 * M * K * batch operations
    let flops = 2.0 * args.m as f64 * args.k as f64 * args.batch as f64;
    let gflops = flops * args.reps as f64 / (total_ms / 1000.0) / 1e9;

    println!(
        "=== Q5_K {} Benchmark ===",
        if args.batch == 1 { "GEMV" } else { "GEMM" }
    );
    println!(
        "M={} K={} batch={} threads={}",
        args.m, args.k, args.batch, args.threads
    );
    println!(
        "Total: {:.2} ms, Avg: {:.3} ms, GFLOPS: {:.2}",
        total_ms, avg_ms, gflops
    );
}

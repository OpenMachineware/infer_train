// Compare single GEMM operation performance
use clap::Parser;
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::gemm::{
    mul_mat_q5_k, mul_mat_q5_k_parallel_safe,
};
#[cfg(target_arch = "aarch64")]
use infer_train::types::{BlockQ8_K, QK_K};

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "4864")]
    rows: usize,
    #[arg(long, default_value = "1536")]
    cols: usize,
    #[arg(long, default_value = "512")]
    batch: usize,
    #[arg(long, default_value = "8")]
    threads: usize,
}

#[cfg(target_arch = "aarch64")]
fn main() {
    let args = Args::parse();

    let rows = args.rows;
    let cols = args.cols;
    let batch = args.batch;
    let n_threads = args.threads;
    let nb = cols / QK_K;

    println!("=== Single GEMM Performance ===");
    println!("Shape: {}x{} x {}x{}", rows, cols, cols, batch);
    println!("Threads: {}", n_threads);

    // Create fake weights (Q5_K)
    // Q5_K block size: 176 bytes (see BlockQ5_K)
    const Q5_K_BLOCK_SIZE: usize = 176;
    let weight_size = rows * nb * Q5_K_BLOCK_SIZE;
    let mut weight_data = vec![0u8; weight_size];

    // Initialize with non-zero pattern
    for (i, b) in weight_data.iter_mut().enumerate() {
        *b = ((i * 7 + 13) % 256) as u8;
    }

    // Create fake input (Q8_K)
    let input_size = batch * nb;
    let mut input: Vec<BlockQ8_K> = (0..input_size)
        .map(|i| BlockQ8_K {
            d: 1.0,
            qs: core::array::from_fn(|j| ((i * 17 + j * 3 + 5) % 256) as i8),
            bsums: core::array::from_fn(|j| ((i + j) % 100) as i16),
        })
        .collect();

    // Create output buffer
    let mut output = vec![0.0f32; batch * rows];

    // Warmup
    for _ in 0..3 {
        mul_mat_q5_k(
            &weight_data,
            0,
            &input,
            &mut output,
            rows,
            cols,
            batch,
            n_threads,
        )
        .unwrap();
    }

    // Benchmark
    let iterations = 10;
    let mut total_us = 0u64;

    for _ in 0..iterations {
        let start = Instant::now();
        mul_mat_q5_k(
            &weight_data,
            0,
            &input,
            &mut output,
            rows,
            cols,
            batch,
            n_threads,
        )
        .unwrap();
        total_us += start.elapsed().as_micros() as u64;
    }

    let avg_ms = total_us as f64 / iterations as f64 / 1000.0;
    let gflops =
        (2.0 * rows as f64 * cols as f64 * batch as f64) / (avg_ms * 1e6);

    println!("\nmul_mat_q5_k:");
    println!("  Avg time: {:.2} ms", avg_ms);
    println!("  Throughput: {:.2} GFLOPS", gflops);

    // Also test parallel_safe version
    let mut output2 = vec![0.0f32; batch * rows];

    for _ in 0..3 {
        mul_mat_q5_k_parallel_safe(
            &weight_data,
            0,
            &input,
            &mut output2,
            rows,
            cols,
            batch,
            n_threads,
        )
        .unwrap();
    }

    let mut total_us2 = 0u64;
    for _ in 0..iterations {
        let start = Instant::now();
        mul_mat_q5_k_parallel_safe(
            &weight_data,
            0,
            &input,
            &mut output2,
            rows,
            cols,
            batch,
            n_threads,
        )
        .unwrap();
        total_us2 += start.elapsed().as_micros() as u64;
    }

    let avg_ms2 = total_us2 as f64 / iterations as f64 / 1000.0;
    let gflops2 =
        (2.0 * rows as f64 * cols as f64 * batch as f64) / (avg_ms2 * 1e6);

    println!("\nmul_mat_q5_k_parallel_safe:");
    println!("  Avg time: {:.2} ms", avg_ms2);
    println!("  Throughput: {:.2} GFLOPS", gflops2);

    println!("\nRatio: {:.2}x", avg_ms / avg_ms2);
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

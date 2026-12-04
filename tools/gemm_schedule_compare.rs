// Compare GEMM scheduling: GraphExecutor (work-stealing) vs parallel_fixed_raw
use clap::Parser;
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::gemm::{
    GemmOp, gemm_batch, gemm_batch_parallel_safe,
};
#[cfg(target_arch = "aarch64")]
use infer_train::backend::thread_pool::GraphExecutor;
#[cfg(target_arch = "aarch64")]
use infer_train::types::{BlockQ8_K, QK_K};

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "8960")]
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

    println!("=== GEMM Scheduling Comparison ===");
    println!("Shape: {}x{} x {}x{}", rows, cols, cols, batch);
    println!("Threads: {}", n_threads);

    // Create fake weights (Q5_K)
    const Q5_K_BLOCK_SIZE: usize = 176;
    let weight_size = rows * nb * Q5_K_BLOCK_SIZE;
    let mut weight_data = vec![0u8; weight_size];
    for (i, b) in weight_data.iter_mut().enumerate() {
        *b = ((i * 7 + 13) % 256) as u8;
    }

    // Create fake input (Q8_K)
    let input_size = batch * nb;
    let input: Vec<BlockQ8_K> = (0..input_size)
        .map(|i| BlockQ8_K {
            d: 1.0,
            qs: core::array::from_fn(|j| ((i * 17 + j * 3 + 5) % 256) as i8),
            bsums: core::array::from_fn(|j| ((i + j) % 100) as i16),
        })
        .collect();

    // Create output
    let mut output = vec![0.0f32; batch * rows];

    // Create GemmOp
    let op = GemmOp::new(
        &weight_data,
        0,
        &input,
        &mut output,
        rows,
        cols,
        batch,
        infer_train::types::QuantType::Q5_K,
    );

    println!(
        "\nGemmOp: chunk_size={}, n_chunks={}",
        op.chunk_size,
        op.n_chunks()
    );

    let ops = vec![op];

    // Warmup
    for _ in 0..3 {
        let mut output1 = vec![0.0f32; batch * rows];
        let mut ops1: Vec<GemmOp> = vec![GemmOp::new(
            &weight_data,
            0,
            &input,
            &mut output1,
            rows,
            cols,
            batch,
            infer_train::types::QuantType::Q5_K,
        )];
        unsafe {
            gemm_batch_parallel_safe(&ops1, n_threads);
        }
    }

    // Test parallel_fixed_raw (gemm_batch_parallel_safe)
    let iterations = 10;
    let mut total_us = 0u64;

    for _ in 0..iterations {
        let mut output1 = vec![0.0f32; batch * rows];
        let mut ops1: Vec<GemmOp> = vec![GemmOp::new(
            &weight_data,
            0,
            &input,
            &mut output1,
            rows,
            cols,
            batch,
            infer_train::types::QuantType::Q5_K,
        )];

        let start = Instant::now();
        unsafe {
            gemm_batch_parallel_safe(&ops1, n_threads);
        }
        total_us += start.elapsed().as_micros() as u64;
    }

    let avg_ms = total_us as f64 / iterations as f64 / 1000.0;
    let gflops =
        (2.0 * rows as f64 * cols as f64 * batch as f64) / (avg_ms * 1e6);

    println!("\ngemm_batch_parallel_safe (parallel_fixed_raw):");
    println!("  Avg time: {:.2} ms", avg_ms);
    println!("  Throughput: {:.2} GFLOPS", gflops);

    // Test GraphExecutor (work-stealing)
    let executor = GraphExecutor::new(n_threads);
    let mut total_us2 = 0u64;

    for _ in 0..iterations {
        let mut output2 = vec![0.0f32; batch * rows];
        let mut ops2: Vec<GemmOp> = vec![GemmOp::new(
            &weight_data,
            0,
            &input,
            &mut output2,
            rows,
            cols,
            batch,
            infer_train::types::QuantType::Q5_K,
        )];

        let start = Instant::now();
        unsafe {
            gemm_batch(&ops2, n_threads, &executor);
        }
        total_us2 += start.elapsed().as_micros() as u64;
    }

    let avg_ms2 = total_us2 as f64 / iterations as f64 / 1000.0;
    let gflops2 =
        (2.0 * rows as f64 * cols as f64 * batch as f64) / (avg_ms2 * 1e6);

    println!("\ngemm_batch (GraphExecutor, work-stealing):");
    println!("  Avg time: {:.2} ms", avg_ms2);
    println!("  Throughput: {:.2} GFLOPS", gflops2);

    println!("\nRatio: {:.2}x", avg_ms2 / avg_ms);
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

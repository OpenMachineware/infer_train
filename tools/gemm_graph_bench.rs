// Compare gemm_graph_work_fn vs mul_mat_q5_k performance
use clap::Parser;
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::gemm::{GemmOp, gemm_graph_work_fn};
#[cfg(target_arch = "aarch64")]
use infer_train::types::{BlockQ8_K, QK_K};

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "2432")]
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

    println!("=== GEMM Graph Work Function Benchmark ===");
    println!("Shape: {}x{} x {}x{}", rows, cols, cols, batch);
    println!("Threads: {}", n_threads);

    // Create fake weights (Q5_K)
    const Q5_K_BLOCK_SIZE: usize = 176;
    let weight_size = rows * nb * Q5_K_BLOCK_SIZE;
    let weight_data: Vec<u8> =
        (0..weight_size).map(|i| ((i * 7 + 13) % 256) as u8).collect();

    // Create fake input (Q8_K)
    let input_size = batch * nb;
    let input: Vec<BlockQ8_K> = (0..input_size)
        .map(|i| BlockQ8_K {
            d: 1.0,
            qs: core::array::from_fn(|j| ((i * 17 + j * 3 + 5) % 256) as i8),
            bsums: core::array::from_fn(|j| ((i + j) % 100) as i16),
        })
        .collect();

    // Create output buffer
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

    let total_chunks = op.n_chunks();
    println!("Total chunks: {}", total_chunks);
    println!("Chunk size: {}", op.chunk_size);

    // Warmup
    let ops = vec![op.clone()];
    for _ in 0..3 {
        for chunk in 0..total_chunks {
            unsafe {
                gemm_graph_work_fn(chunk, 0, &ops as *const _ as *const u8);
            }
        }
    }

    // Benchmark gemm_graph_work_fn (simulating single-threaded execution)
    let iterations = 5;
    let mut total_us = 0u64;

    for _ in 0..iterations {
        let start = Instant::now();
        for chunk in 0..total_chunks {
            unsafe {
                gemm_graph_work_fn(chunk, 0, &ops as *const _ as *const u8);
            }
        }
        total_us += start.elapsed().as_micros() as u64;
    }

    let avg_ms = total_us as f64 / iterations as f64 / 1000.0;
    let gflops =
        (2.0 * rows as f64 * cols as f64 * batch as f64) / (avg_ms * 1e6);

    println!("\ngemm_graph_work_fn (single-threaded):");
    println!("  Avg time: {:.2} ms", avg_ms);
    println!("  Throughput: {:.2} GFLOPS", gflops);

    // Test multi-threaded using GraphExecutor
    use infer_train::backend::thread_pool::{GraphExecutor, GraphOp};
    let executor = GraphExecutor::new(n_threads);

    // Warmup
    for _ in 0..3 {
        let graph_op = GraphOp::new(
            total_chunks,
            gemm_graph_work_fn,
            &ops as *const _ as *const u8,
        );
        unsafe {
            executor.execute(&[graph_op]);
        }
    }

    let mut total_us_mt = 0u64;
    for _ in 0..iterations {
        let graph_op = GraphOp::new(
            total_chunks,
            gemm_graph_work_fn,
            &ops as *const _ as *const u8,
        );
        let start = Instant::now();
        unsafe {
            executor.execute(&[graph_op]);
        }
        total_us_mt += start.elapsed().as_micros() as u64;
    }

    let avg_ms_mt = total_us_mt as f64 / iterations as f64 / 1000.0;
    let gflops_mt =
        (2.0 * rows as f64 * cols as f64 * batch as f64) / (avg_ms_mt * 1e6);

    println!("\nGraphExecutor ({} threads):", n_threads);
    println!("  Avg time: {:.2} ms", avg_ms_mt);
    println!("  Throughput: {:.2} GFLOPS", gflops_mt);
    println!("  Speedup: {:.2}x", avg_ms / avg_ms_mt);
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

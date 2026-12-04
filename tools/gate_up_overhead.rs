// Analyze gate_up_proj overhead
use clap::Parser;
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::gemm::{GemmOp, gemm_graph_work_fn};
#[cfg(target_arch = "aarch64")]
use infer_train::backend::thread_pool::{GraphExecutor, GraphOp};
#[cfg(target_arch = "aarch64")]
use infer_train::types::{BlockQ5_K, BlockQ8_K, QK_K, QuantType};

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "2432")]
    rows: usize, // gate/up output size
    #[arg(long, default_value = "1536")]
    cols: usize, // hidden size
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

    println!("=== Gate/Up Projection Overhead Analysis ===");
    println!("Shape: {}x{} x {}x{} (each)", rows, cols, cols, batch);
    println!("Threads: {}", n_threads);

    // Create fake weights (Q5_K)
    const Q5_K_BLOCK_SIZE: usize = 176;
    let weight_size = rows * nb * Q5_K_BLOCK_SIZE;
    let gate_weights: Vec<u8> =
        (0..weight_size).map(|i| ((i * 7 + 13) % 256) as u8).collect();
    let up_weights: Vec<u8> =
        (0..weight_size).map(|i| ((i * 11 + 17) % 256) as u8).collect();

    // Create fake input (Q8_K)
    let input_size = batch * nb;
    let input: Vec<BlockQ8_K> = (0..input_size)
        .map(|i| BlockQ8_K {
            d: 1.0,
            qs: core::array::from_fn(|j| ((i * 17 + j * 3 + 5) % 256) as i8),
            bsums: core::array::from_fn(|j| ((i + j) % 100) as i16),
        })
        .collect();

    // Create output buffers
    let mut gate_output = vec![0.0f32; batch * rows];
    let mut up_output = vec![0.0f32; batch * rows];

    // Warmup
    let executor = GraphExecutor::new(n_threads);
    for _ in 0..3 {
        let gate_op = GemmOp::new(
            &gate_weights,
            0,
            &input,
            &mut gate_output,
            rows,
            cols,
            batch,
            QuantType::Q5_K,
        );
        let up_op = GemmOp::new(
            &up_weights,
            0,
            &input,
            &mut up_output,
            rows,
            cols,
            batch,
            QuantType::Q5_K,
        );
        let ops = vec![gate_op, up_op];
        let total_chunks: usize = ops.iter().map(|op| op.n_chunks()).sum();
        let graph_op = GraphOp::new(
            total_chunks,
            gemm_graph_work_fn,
            &ops as *const _ as *const u8,
        );
        unsafe {
            executor.execute(&[graph_op]);
        }
        std::mem::forget(ops);
    }

    // Detailed breakdown
    let iterations = 10;
    let mut total_create_ops_us = 0u64;
    let mut total_execute_us = 0u64;
    let mut total_forget_us = 0u64;

    for _ in 0..iterations {
        // Step 1: Create GemmOps
        let t1 = Instant::now();
        let gate_op = GemmOp::new(
            &gate_weights,
            0,
            &input,
            &mut gate_output,
            rows,
            cols,
            batch,
            QuantType::Q5_K,
        );
        let up_op = GemmOp::new(
            &up_weights,
            0,
            &input,
            &mut up_output,
            rows,
            cols,
            batch,
            QuantType::Q5_K,
        );
        let ops = vec![gate_op, up_op];
        total_create_ops_us += t1.elapsed().as_micros() as u64;

        // Step 2: Calculate chunks and create GraphOp
        let t2 = Instant::now();
        let total_chunks: usize = ops.iter().map(|op| op.n_chunks()).sum();
        let graph_op = GraphOp::new(
            total_chunks,
            gemm_graph_work_fn,
            &ops as *const _ as *const u8,
        );
        total_create_ops_us += t2.elapsed().as_micros() as u64;

        // Step 3: Execute
        let t3 = Instant::now();
        unsafe {
            executor.execute(&[graph_op]);
        }
        total_execute_us += t3.elapsed().as_micros() as u64;

        // Step 4: Forget
        let t4 = Instant::now();
        std::mem::forget(ops);
        total_forget_us += t4.elapsed().as_micros() as u64;
    }

    println!("\nBreakdown (per iteration):");
    println!(
        "  Create GemmOps + GraphOp: {:.2} us",
        total_create_ops_us as f64 / iterations as f64
    );
    println!(
        "  Execute: {:.2} ms",
        total_execute_us as f64 / iterations as f64 / 1000.0
    );
    println!("  Forget: {:.2} us", total_forget_us as f64 / iterations as f64);
    println!(
        "  Total: {:.2} ms",
        (total_create_ops_us + total_execute_us + total_forget_us) as f64
            / iterations as f64
            / 1000.0
    );

    let total_flops = 2.0 * rows as f64 * cols as f64 * batch as f64 * 2.0; // 2 GEMMs
    let gflops =
        total_flops / (total_execute_us as f64 / iterations as f64 * 1000.0);
    println!("\nThroughput: {:.2} GFLOPS", gflops);
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

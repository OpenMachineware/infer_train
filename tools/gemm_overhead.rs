// Test GEMM overhead: direct vs graph executor
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::gemm::{
    GemmOp, GemmOpsPtr, gemm_graph_work_fn, mul_mat_q5_k,
};
#[cfg(target_arch = "aarch64")]
use infer_train::backend::thread_pool::GraphExecutor;
#[cfg(target_arch = "aarch64")]
use infer_train::types::{BlockQ8_K, QK_K, QuantType};

#[cfg(target_arch = "aarch64")]
fn create_q8k_input(batch: usize, nb: usize) -> Vec<BlockQ8_K> {
    (0..batch * nb)
        .map(|i| BlockQ8_K {
            d: 1.0,
            qs: core::array::from_fn(|j| ((i * 17 + j * 3 + 5) % 256) as i8),
            bsums: core::array::from_fn(|j| ((i + j) % 100) as i16),
        })
        .collect()
}

#[cfg(target_arch = "aarch64")]
fn main() {
    let rows = 8960;
    let cols = 1536;
    let batch = 512;
    let n_threads = 8;
    let nb = cols / QK_K;

    println!("=== GEMM Overhead Test ===");
    println!("Shape: {}x{} x {}x{}", rows, cols, cols, batch);
    println!("Threads: {}", n_threads);
    println!();

    // Create weights for two GEMMs (gate and up)
    const Q5_K_BLOCK_SIZE: usize = 176;
    let weight_size = rows * nb * Q5_K_BLOCK_SIZE;
    let weight1: Vec<u8> =
        (0..weight_size).map(|i| ((i * 7 + 13) % 256) as u8).collect();
    let weight2: Vec<u8> =
        (0..weight_size).map(|i| ((i * 11 + 17) % 256) as u8).collect();

    let input = create_q8k_input(batch, nb);
    let mut output1 = vec![0.0f32; batch * rows];
    let mut output2 = vec![0.0f32; batch * rows];

    let iterations = 10;

    // Method 1: Sequential mul_mat calls
    println!("Method 1: Sequential mul_mat_q5_k (2 calls)");
    for _ in 0..3 {
        let _ = mul_mat_q5_k(
            &weight1,
            0,
            &input,
            &mut output1,
            rows,
            cols,
            batch,
            n_threads,
        );
        let _ = mul_mat_q5_k(
            &weight2,
            0,
            &input,
            &mut output2,
            rows,
            cols,
            batch,
            n_threads,
        );
    }

    let mut total_ns = 0u64;
    for _ in 0..iterations {
        let start = Instant::now();
        let _ = mul_mat_q5_k(
            &weight1,
            0,
            &input,
            &mut output1,
            rows,
            cols,
            batch,
            n_threads,
        );
        let _ = mul_mat_q5_k(
            &weight2,
            0,
            &input,
            &mut output2,
            rows,
            cols,
            batch,
            n_threads,
        );
        total_ns += start.elapsed().as_nanos() as u64;
    }
    let avg1 = total_ns as f64 / iterations as f64 / 1_000_000.0;
    println!("  Avg time: {:.2} ms", avg1);

    // Method 2: Graph executor
    println!("\nMethod 2: Graph executor (2 GEMMs in 1 sync)");
    let graph = GraphExecutor::new(n_threads);

    for _ in 0..3 {
        let ops: Vec<GemmOp> = vec![
            GemmOp::new(
                &weight1,
                0,
                &input,
                &mut output1,
                rows,
                cols,
                batch,
                QuantType::Q5_K,
            ),
            GemmOp::new(
                &weight2,
                0,
                &input,
                &mut output2,
                rows,
                cols,
                batch,
                QuantType::Q5_K,
            ),
        ];
        let total_chunks: usize = ops.iter().map(|op| op.n_chunks()).sum();
        let ops_wrapper = GemmOpsPtr { ptr: ops.as_ptr(), len: ops.len() };
        unsafe {
            let graph_op = infer_train::backend::thread_pool::GraphOp::new(
                total_chunks,
                gemm_graph_work_fn,
                &ops_wrapper as *const _ as *const u8,
            );
            graph.execute(&[graph_op]);
        }
    }

    let mut total_ns = 0u64;
    for _ in 0..iterations {
        let ops: Vec<GemmOp> = vec![
            GemmOp::new(
                &weight1,
                0,
                &input,
                &mut output1,
                rows,
                cols,
                batch,
                QuantType::Q5_K,
            ),
            GemmOp::new(
                &weight2,
                0,
                &input,
                &mut output2,
                rows,
                cols,
                batch,
                QuantType::Q5_K,
            ),
        ];
        let total_chunks: usize = ops.iter().map(|op| op.n_chunks()).sum();
        let ops_wrapper = GemmOpsPtr { ptr: ops.as_ptr(), len: ops.len() };

        let start = Instant::now();
        unsafe {
            let graph_op = infer_train::backend::thread_pool::GraphOp::new(
                total_chunks,
                gemm_graph_work_fn,
                &ops_wrapper as *const _ as *const u8,
            );
            graph.execute(&[graph_op]);
        }
        total_ns += start.elapsed().as_nanos() as u64;
    }
    let avg2 = total_ns as f64 / iterations as f64 / 1_000_000.0;
    println!("  Avg time: {:.2} ms", avg2);

    // Method 3: Parallel_stealing_raw (no graph overhead)
    println!("\nMethod 3: parallel_stealing_raw (no graph overhead)");
    for _ in 0..3 {
        let ops: Vec<GemmOp> = vec![
            GemmOp::new(
                &weight1,
                0,
                &input,
                &mut output1,
                rows,
                cols,
                batch,
                QuantType::Q5_K,
            ),
            GemmOp::new(
                &weight2,
                0,
                &input,
                &mut output2,
                rows,
                cols,
                batch,
                QuantType::Q5_K,
            ),
        ];
        let total_chunks: usize = ops.iter().map(|op| op.n_chunks()).sum();
        let ops_wrapper = GemmOpsPtr { ptr: ops.as_ptr(), len: ops.len() };
        unsafe {
            infer_train::backend::thread_pool::parallel_stealing_raw(
                total_chunks,
                n_threads,
                gemm_graph_work_fn,
                &ops_wrapper as *const _ as *const u8,
            );
        }
    }

    let mut total_ns = 0u64;
    for _ in 0..iterations {
        let ops: Vec<GemmOp> = vec![
            GemmOp::new(
                &weight1,
                0,
                &input,
                &mut output1,
                rows,
                cols,
                batch,
                QuantType::Q5_K,
            ),
            GemmOp::new(
                &weight2,
                0,
                &input,
                &mut output2,
                rows,
                cols,
                batch,
                QuantType::Q5_K,
            ),
        ];
        let total_chunks: usize = ops.iter().map(|op| op.n_chunks()).sum();
        let ops_wrapper = GemmOpsPtr { ptr: ops.as_ptr(), len: ops.len() };

        let start = Instant::now();
        unsafe {
            infer_train::backend::thread_pool::parallel_stealing_raw(
                total_chunks,
                n_threads,
                gemm_graph_work_fn,
                &ops_wrapper as *const _ as *const u8,
            );
        }
        total_ns += start.elapsed().as_nanos() as u64;
    }
    let avg3 = total_ns as f64 / iterations as f64 / 1_000_000.0;
    println!("  Avg time: {:.2} ms", avg3);

    println!("\n--- Summary ---");
    println!("Sequential:        {:.2} ms", avg1);
    println!(
        "Graph executor:    {:.2} ms (overhead: {:.1}%)",
        avg2,
        (avg2 / avg1 - 1.0) * 100.0
    );
    println!(
        "Parallel_stealing: {:.2} ms (overhead: {:.1}%)",
        avg3,
        (avg3 / avg1 - 1.0) * 100.0
    );
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {}

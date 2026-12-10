// Test complete GEMM overhead including tensor lookup and allocation
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::gemm::{
    GemmOp, gemm_graph_work_fn, mul_mat_q5_k,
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

    println!("=== GEMM Full Overhead Test ===");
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

    let iterations = 50;

    // Method 1: Zero overhead - just GEMM
    println!("Method 1: Direct GEMM (zero overhead)");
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

    // Method 2: With GemmOp creation overhead
    println!("\nMethod 2: GemmOp creation + graph executor");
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
        unsafe {
            let graph_op = infer_train::backend::thread_pool::GraphOp::new(
                total_chunks,
                gemm_graph_work_fn,
                &ops as *const _ as *const u8,
            );
            graph.execute(&[graph_op]);
        }
    }

    let mut total_ns = 0u64;
    for _ in 0..iterations {
        let start = Instant::now();

        // Simulate the exact code path in linear_gemm_batch_graph
        let mut gemm_ops: Vec<GemmOp> = Vec::with_capacity(2);

        // Tensor lookups (simulated with direct references)
        let stride1 = 0usize;
        let out_features1 = rows;
        let quant_type1 = QuantType::Q5_K;

        gemm_ops.push(GemmOp::new(
            &weight1,
            stride1,
            &input,
            &mut output1,
            out_features1,
            cols,
            batch,
            quant_type1,
        ));

        let stride2 = 0usize;
        let out_features2 = rows;
        let quant_type2 = QuantType::Q5_K;

        gemm_ops.push(GemmOp::new(
            &weight2,
            stride2,
            &input,
            &mut output2,
            out_features2,
            cols,
            batch,
            quant_type2,
        ));

        let total_chunks: usize = gemm_ops.iter().map(|op| op.n_chunks()).sum();

        unsafe {
            let graph_op = infer_train::backend::thread_pool::GraphOp::new(
                total_chunks,
                gemm_graph_work_fn,
                &gemm_ops as *const _ as *const u8,
            );
            graph.execute(&[graph_op]);
        }

        total_ns += start.elapsed().as_nanos() as u64;
    }
    let avg2 = total_ns as f64 / iterations as f64 / 1_000_000.0;
    println!("  Avg time: {:.2} ms", avg2);

    // Method 3: Pre-allocated GemmOps
    println!("\nMethod 3: Pre-allocated GemmOps (no allocation overhead)");

    // Pre-create GemmOps
    let op1 = GemmOp::new(
        &weight1,
        0,
        &input,
        &mut output1,
        rows,
        cols,
        batch,
        QuantType::Q5_K,
    );
    let op2 = GemmOp::new(
        &weight2,
        0,
        &input,
        &mut output2,
        rows,
        cols,
        batch,
        QuantType::Q5_K,
    );
    let total_chunks = op1.n_chunks() + op2.n_chunks();

    // Warmup
    for _ in 0..3 {
        unsafe {
            let ops = vec![op1.clone(), op2.clone()];
            let graph_op = infer_train::backend::thread_pool::GraphOp::new(
                total_chunks,
                gemm_graph_work_fn,
                &ops as *const _ as *const u8,
            );
            graph.execute(&[graph_op]);
        }
    }

    let mut total_ns = 0u64;
    for _ in 0..iterations {
        let start = Instant::now();

        unsafe {
            let ops = vec![op1.clone(), op2.clone()];
            let graph_op = infer_train::backend::thread_pool::GraphOp::new(
                total_chunks,
                gemm_graph_work_fn,
                &ops as *const _ as *const u8,
            );
            graph.execute(&[graph_op]);
        }

        total_ns += start.elapsed().as_nanos() as u64;
    }
    let avg3 = total_ns as f64 / iterations as f64 / 1_000_000.0;
    println!("  Avg time: {:.2} ms", avg3);

    println!("\n--- Summary ---");
    println!("Direct GEMM:      {:.2} ms (baseline)", avg1);
    println!(
        "With allocation:  {:.2} ms (overhead: {:.1}%)",
        avg2,
        (avg2 / avg1 - 1.0) * 100.0
    );
    println!(
        "Pre-allocated:    {:.2} ms (overhead: {:.1}%)",
        avg3,
        (avg3 / avg1 - 1.0) * 100.0
    );
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {}

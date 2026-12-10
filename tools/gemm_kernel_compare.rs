// Compare two GEMM kernel implementations
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::gemm::{
    GemmOp, gemm_single_work_fn, mul_mat_q5_k,
};
#[cfg(target_arch = "aarch64")]
use infer_train::types::{BlockQ8_K, QK_K};

#[cfg(target_arch = "aarch64")]
fn zero_q8k() -> BlockQ8_K {
    BlockQ8_K { d: 0.0, qs: [0i8; 256], bsums: [0i16; 16] }
}

#[cfg(target_arch = "aarch64")]
fn main() {
    let rows = 8960;
    let cols = 1536;
    let batch = 512;
    let n_threads = 8;
    let nb = cols / QK_K;

    println!("=== GEMM Kernel Comparison ===");
    println!("Shape: {}x{} x {}x{}", rows, cols, cols, batch);
    println!("Threads: {}", n_threads);

    // Create weights
    const Q5_K_BLOCK_SIZE: usize = 176;
    let weight_size = rows * nb * Q5_K_BLOCK_SIZE;
    let mut weight_data = vec![0u8; weight_size];
    for (i, b) in weight_data.iter_mut().enumerate() {
        *b = ((i * 7 + 13) % 256) as u8;
    }

    // Create input
    let input: Vec<BlockQ8_K> = (0..batch * nb)
        .map(|i| BlockQ8_K {
            d: 1.0,
            qs: core::array::from_fn(|j| ((i * 17 + j * 3 + 5) % 256) as i8),
            bsums: core::array::from_fn(|j| ((i + j) % 100) as i16),
        })
        .collect();

    // Warmup both kernels
    let mut output1 = vec![0.0f32; batch * rows];
    let mut output2 = vec![0.0f32; batch * rows];

    for _ in 0..3 {
        mul_mat_q5_k(
            &weight_data,
            0,
            &input,
            &mut output1,
            rows,
            cols,
            batch,
            n_threads,
        )
        .unwrap();
    }

    // Test mul_mat_q5_k (simple kernel)
    let iterations = 10;
    let mut total_ns = 0u64;
    for _ in 0..iterations {
        let start = Instant::now();
        mul_mat_q5_k(
            &weight_data,
            0,
            &input,
            &mut output1,
            rows,
            cols,
            batch,
            n_threads,
        )
        .unwrap();
        total_ns += start.elapsed().as_nanos() as u64;
    }
    let avg_ms1 = total_ns as f64 / iterations as f64 / 1_000_000.0;
    let gflops1 =
        (2.0 * rows as f64 * cols as f64 * batch as f64) / (avg_ms1 * 1e6);

    println!("\nmul_mat_q5_k (simple kernel):");
    println!("  Avg time: {:.2} ms", avg_ms1);
    println!("  Throughput: {:.2} GFLOPS", gflops1);

    // Test GemmOp with execute_gemm_chunk (2-rows + prefetch kernel)
    // Simulate what linear_gemm_batch_graph does
    use infer_train::types::QuantType;
    let graph =
        infer_train::backend::thread_pool::GraphExecutor::new(n_threads);

    for _ in 0..3 {
        let mut op = GemmOp::new(
            &weight_data,
            0,
            &input,
            &mut output2,
            rows,
            cols,
            batch,
            QuantType::Q5_K,
        );
        let n_chunks = op.n_chunks();
        unsafe {
            let graph_op = infer_train::backend::thread_pool::GraphOp::new(
                n_chunks,
                gemm_single_work_fn,
                &mut op as *mut _ as *const u8,
            );
            graph.execute(&[graph_op]);
        }
    }

    let mut total_ns2 = 0u64;
    for _ in 0..iterations {
        let mut op = GemmOp::new(
            &weight_data,
            0,
            &input,
            &mut output2,
            rows,
            cols,
            batch,
            QuantType::Q5_K,
        );
        let n_chunks = op.n_chunks();

        let start = Instant::now();
        unsafe {
            let graph_op = infer_train::backend::thread_pool::GraphOp::new(
                n_chunks,
                gemm_single_work_fn,
                &mut op as *mut _ as *const u8,
            );
            graph.execute(&[graph_op]);
        }
        total_ns2 += start.elapsed().as_nanos() as u64;
    }
    let avg_ms2 = total_ns2 as f64 / iterations as f64 / 1_000_000.0;
    let gflops2 =
        (2.0 * rows as f64 * cols as f64 * batch as f64) / (avg_ms2 * 1e6);

    println!("\nGemmOp + execute_gemm_chunk (2-rows + prefetch):");
    println!("  Avg time: {:.2} ms", avg_ms2);
    println!("  Throughput: {:.2} GFLOPS", gflops2);

    println!("\nRatio: {:.2}x", avg_ms2 / avg_ms1);

    // Verify correctness
    let mut correct = true;
    for i in 0..batch * rows {
        if (output1[i] - output2[i]).abs() > 1e-3 {
            correct = false;
            break;
        }
    }
    println!("\nCorrectness: {}", if correct { "OK" } else { "MISMATCH" });
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

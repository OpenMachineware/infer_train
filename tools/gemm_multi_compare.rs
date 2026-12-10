// Compare single vs multiple GEMM performance
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::gemm::{
    GemmOp, gemm_graph_work_fn, mul_mat_q5_k,
};
#[cfg(target_arch = "aarch64")]
use infer_train::types::{BlockQ8_K, QK_K};

#[cfg(target_arch = "aarch64")]
fn create_input(batch: usize, nb: usize) -> Vec<BlockQ8_K> {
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

    println!("=== Multi-GEMM Performance Comparison ===");
    println!("Shape: {}x{} x {}x{} (x2 GEMMs)", rows, cols, cols, batch);
    println!("Threads: {}", n_threads);

    // Create weights
    const Q5_K_BLOCK_SIZE: usize = 176;
    let weight_size = rows * nb * Q5_K_BLOCK_SIZE;
    let gate_weight: Vec<u8> =
        (0..weight_size).map(|i| ((i * 7 + 13) % 256) as u8).collect();
    let up_weight: Vec<u8> =
        (0..weight_size).map(|i| ((i * 11 + 17) % 256) as u8).collect();

    // Create input
    let input = create_input(batch, nb);

    // Create outputs
    let mut gate_out = vec![0.0f32; batch * rows];
    let mut up_out = vec![0.0f32; batch * rows];

    // Method 1: Sequential mul_mat_q5_k calls
    let iterations = 10;

    // Warmup
    for _ in 0..3 {
        mul_mat_q5_k(
            &gate_weight,
            0,
            &input,
            &mut gate_out,
            rows,
            cols,
            batch,
            n_threads,
        )
        .unwrap();
        mul_mat_q5_k(
            &up_weight,
            0,
            &input,
            &mut up_out,
            rows,
            cols,
            batch,
            n_threads,
        )
        .unwrap();
    }

    let mut total_ns = 0u64;
    for _ in 0..iterations {
        let start = Instant::now();
        mul_mat_q5_k(
            &gate_weight,
            0,
            &input,
            &mut gate_out,
            rows,
            cols,
            batch,
            n_threads,
        )
        .unwrap();
        mul_mat_q5_k(
            &up_weight,
            0,
            &input,
            &mut up_out,
            rows,
            cols,
            batch,
            n_threads,
        )
        .unwrap();
        total_ns += start.elapsed().as_nanos() as u64;
    }
    let avg_ms1 = total_ns as f64 / iterations as f64 / 1_000_000.0;
    let flops_per_gemv = 2.0 * rows as f64 * cols as f64 * batch as f64;
    let gflops1 = (2.0 * flops_per_gemv) / (avg_ms1 * 1e6);

    println!("\nSequential mul_mat_q5_k (2 syncs):");
    println!("  Avg time: {:.2} ms", avg_ms1);
    println!("  Throughput: {:.2} GFLOPS", gflops1);

    // Method 2: Graph executor with combined GEMMs
    use infer_train::types::QuantType;
    let graph =
        infer_train::backend::thread_pool::GraphExecutor::new(n_threads);

    // Warmup
    for _ in 0..3 {
        let ops: Vec<GemmOp> = vec![
            GemmOp::new(
                &gate_weight,
                0,
                &input,
                &mut gate_out,
                rows,
                cols,
                batch,
                QuantType::Q5_K,
            ),
            GemmOp::new(
                &up_weight,
                0,
                &input,
                &mut up_out,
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

    let mut total_ns2 = 0u64;
    for _ in 0..iterations {
        let ops: Vec<GemmOp> = vec![
            GemmOp::new(
                &gate_weight,
                0,
                &input,
                &mut gate_out,
                rows,
                cols,
                batch,
                QuantType::Q5_K,
            ),
            GemmOp::new(
                &up_weight,
                0,
                &input,
                &mut up_out,
                rows,
                cols,
                batch,
                QuantType::Q5_K,
            ),
        ];
        let total_chunks: usize = ops.iter().map(|op| op.n_chunks()).sum();

        let start = Instant::now();
        unsafe {
            let graph_op = infer_train::backend::thread_pool::GraphOp::new(
                total_chunks,
                gemm_graph_work_fn,
                &ops as *const _ as *const u8,
            );
            graph.execute(&[graph_op]);
        }
        total_ns2 += start.elapsed().as_nanos() as u64;
    }
    let avg_ms2 = total_ns2 as f64 / iterations as f64 / 1_000_000.0;
    let gflops2 = (2.0 * flops_per_gemv) / (avg_ms2 * 1e6);

    println!("\nGraph executor (1 sync, linear search):");
    println!("  Avg time: {:.2} ms", avg_ms2);
    println!("  Throughput: {:.2} GFLOPS", gflops2);

    println!("\nRatio: {:.2}x", avg_ms2 / avg_ms1);

    // Method 3: Two separate graph executions
    let mut total_ns3 = 0u64;
    for _ in 0..iterations {
        let start = Instant::now();

        // First GEMM
        let mut op1 = GemmOp::new(
            &gate_weight,
            0,
            &input,
            &mut gate_out,
            rows,
            cols,
            batch,
            QuantType::Q5_K,
        );
        let n_chunks1 = op1.n_chunks();
        unsafe {
            let graph_op = infer_train::backend::thread_pool::GraphOp::new(
                n_chunks1,
                infer_train::backend::arm::gemm::gemm_single_work_fn,
                &mut op1 as *mut _ as *const u8,
            );
            graph.execute(&[graph_op]);
        }

        // Second GEMM
        let mut op2 = GemmOp::new(
            &up_weight,
            0,
            &input,
            &mut up_out,
            rows,
            cols,
            batch,
            QuantType::Q5_K,
        );
        let n_chunks2 = op2.n_chunks();
        unsafe {
            let graph_op = infer_train::backend::thread_pool::GraphOp::new(
                n_chunks2,
                infer_train::backend::arm::gemm::gemm_single_work_fn,
                &mut op2 as *mut _ as *const u8,
            );
            graph.execute(&[graph_op]);
        }

        total_ns3 += start.elapsed().as_nanos() as u64;
    }
    let avg_ms3 = total_ns3 as f64 / iterations as f64 / 1_000_000.0;
    let gflops3 = (2.0 * flops_per_gemv) / (avg_ms3 * 1e6);

    println!("\nTwo separate graph executions (2 syncs):");
    println!("  Avg time: {:.2} ms", avg_ms3);
    println!("  Throughput: {:.2} GFLOPS", gflops3);

    println!("\n--- Summary ---");
    println!(
        "Sequential mul_mat_q5_k: {:.2} ms, {:.2} GFLOPS",
        avg_ms1, gflops1
    );
    println!(
        "Combined graph exec:     {:.2} ms, {:.2} GFLOPS",
        avg_ms2, gflops2
    );
    println!(
        "Separate graph exec:     {:.2} ms, {:.2} GFLOPS",
        avg_ms3, gflops3
    );
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

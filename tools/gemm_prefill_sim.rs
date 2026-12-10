// Simulate the exact prefill GEMM path
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::gemm::{
    GemmOp, gemm_graph_work_fn, mul_mat_q5_k,
};
#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::quant::quantize_row_q8_k;
#[cfg(target_arch = "aarch64")]
use infer_train::types::{BlockQ8_K, QK_K, QuantType};

#[cfg(target_arch = "aarch64")]
fn main() {
    let hidden_size = 1536;
    let intermediate_size = 8960;
    let n_tokens = 512;
    let n_threads = 8;
    let nb = hidden_size / QK_K;

    println!("=== Prefill GEMM Simulation ===");
    println!(
        "hidden_size: {}, intermediate_size: {}",
        hidden_size, intermediate_size
    );
    println!("n_tokens: {}, n_threads: {}", n_tokens, n_threads);

    // Create f32 input (like after RMS norm)
    let f32_input: Vec<f32> = (0..n_tokens * hidden_size)
        .map(|i| ((i % 100) as f32 / 100.0))
        .collect();

    // Create quantized input buffer
    let mut q8k_input: Vec<BlockQ8_K> =
        vec![
            BlockQ8_K { d: 0.0, qs: [0i8; 256], bsums: [0i16; 16] };
            n_tokens * nb
        ];

    // Create weights (same as q5k_bench)
    const Q5_K_BLOCK_SIZE: usize = 176;
    let gate_weight_size = intermediate_size * nb * Q5_K_BLOCK_SIZE;
    let up_weight_size = intermediate_size * nb * Q5_K_BLOCK_SIZE;
    let gate_weight: Vec<u8> =
        (0..gate_weight_size).map(|i| ((i * 7 + 13) % 256) as u8).collect();
    let up_weight: Vec<u8> =
        (0..up_weight_size).map(|i| ((i * 11 + 17) % 256) as u8).collect();

    // Create outputs
    let mut gate_out = vec![0.0f32; n_tokens * intermediate_size];
    let mut up_out = vec![0.0f32; n_tokens * intermediate_size];

    let iterations = 10;

    // === Method 1: Full simulation with quantization ===
    println!("\n=== Full simulation with quantization ===");

    // Warmup
    for _ in 0..3 {
        // Quantize input
        for t in 0..n_tokens {
            quantize_row_q8_k(
                &f32_input[t * hidden_size..(t + 1) * hidden_size],
                &mut q8k_input[t * nb..(t + 1) * nb],
            );
        }
        // GEMMs
        mul_mat_q5_k(
            &gate_weight,
            0,
            &q8k_input,
            &mut gate_out,
            intermediate_size,
            hidden_size,
            n_tokens,
            n_threads,
        )
        .unwrap();
        mul_mat_q5_k(
            &up_weight,
            0,
            &q8k_input,
            &mut up_out,
            intermediate_size,
            hidden_size,
            n_tokens,
            n_threads,
        )
        .unwrap();
    }

    let mut quant_ns = 0u64;
    let mut gemm_ns = 0u64;
    let mut total_ns = 0u64;

    for _ in 0..iterations {
        let total_start = Instant::now();

        // Quantize input
        let quant_start = Instant::now();
        for t in 0..n_tokens {
            quantize_row_q8_k(
                &f32_input[t * hidden_size..(t + 1) * hidden_size],
                &mut q8k_input[t * nb..(t + 1) * nb],
            );
        }
        quant_ns += quant_start.elapsed().as_nanos() as u64;

        // GEMMs
        let gemm_start = Instant::now();
        mul_mat_q5_k(
            &gate_weight,
            0,
            &q8k_input,
            &mut gate_out,
            intermediate_size,
            hidden_size,
            n_tokens,
            n_threads,
        )
        .unwrap();
        mul_mat_q5_k(
            &up_weight,
            0,
            &q8k_input,
            &mut up_out,
            intermediate_size,
            hidden_size,
            n_tokens,
            n_threads,
        )
        .unwrap();
        gemm_ns += gemm_start.elapsed().as_nanos() as u64;

        total_ns += total_start.elapsed().as_nanos() as u64;
    }

    let avg_quant_ms = quant_ns as f64 / iterations as f64 / 1_000_000.0;
    let avg_gemm_ms = gemm_ns as f64 / iterations as f64 / 1_000_000.0;
    let avg_total_ms = total_ns as f64 / iterations as f64 / 1_000_000.0;

    let flops_per_gemm =
        2.0 * intermediate_size as f64 * hidden_size as f64 * n_tokens as f64;
    let gflops = (2.0 * flops_per_gemm) / (avg_gemm_ms * 1e6);

    println!("Quantization: {:.2} ms", avg_quant_ms);
    println!("GEMMs: {:.2} ms ({:.2} GFLOPS)", avg_gemm_ms, gflops);
    println!("Total: {:.2} ms", avg_total_ms);

    // === Method 2: Using graph executor (like prefill does) ===
    println!("\n=== Graph executor (prefill path) ===");

    let graph =
        infer_train::backend::thread_pool::GraphExecutor::new(n_threads);

    // Warmup
    for _ in 0..3 {
        let ops: Vec<GemmOp> = vec![
            GemmOp::new(
                &gate_weight,
                0,
                &q8k_input,
                &mut gate_out,
                intermediate_size,
                hidden_size,
                n_tokens,
                QuantType::Q5_K,
            ),
            GemmOp::new(
                &up_weight,
                0,
                &q8k_input,
                &mut up_out,
                intermediate_size,
                hidden_size,
                n_tokens,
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

    let mut graph_gemm_ns = 0u64;
    for _ in 0..iterations {
        let ops: Vec<GemmOp> = vec![
            GemmOp::new(
                &gate_weight,
                0,
                &q8k_input,
                &mut gate_out,
                intermediate_size,
                hidden_size,
                n_tokens,
                QuantType::Q5_K,
            ),
            GemmOp::new(
                &up_weight,
                0,
                &q8k_input,
                &mut up_out,
                intermediate_size,
                hidden_size,
                n_tokens,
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
        graph_gemm_ns += start.elapsed().as_nanos() as u64;
    }

    let avg_graph_ms = graph_gemm_ns as f64 / iterations as f64 / 1_000_000.0;
    let gflops_graph = (2.0 * flops_per_gemm) / (avg_graph_ms * 1e6);

    println!(
        "Graph GEMMs: {:.2} ms ({:.2} GFLOPS)",
        avg_graph_ms, gflops_graph
    );

    println!("\n--- Comparison ---");
    println!("Sequential: {:.2} GFLOPS", gflops);
    println!("Graph exec: {:.2} GFLOPS", gflops_graph);
    println!("Ratio: {:.2}x", avg_graph_ms / avg_gemm_ms);
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

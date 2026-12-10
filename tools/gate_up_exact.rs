// Exact simulation of gate_up_proj in prefill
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

    println!("=== Exact gate_up_proj simulation ===");
    println!(
        "hidden_size: {}, intermediate_size: {}",
        hidden_size, intermediate_size
    );
    println!("n_tokens: {}, n_threads: {}", n_tokens, n_threads);

    // Create f32 input (simulating after RMS norm)
    let f32_input: Vec<f32> = (0..n_tokens * hidden_size)
        .map(|i| ((i % 100) as f32 / 100.0))
        .collect();

    // Create quantized input buffer
    let mut q8k_input: Vec<BlockQ8_K> =
        vec![
            BlockQ8_K { d: 0.0, qs: [0i8; 256], bsums: [0i16; 16] };
            n_tokens * nb
        ];

    // Create weights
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

    // Test 1: Exact path with quantization
    println!("\n=== Test 1: Quantize + Sequential GEMMs ===");
    let mut total_quant_ns = 0u64;
    let mut total_gemm_ns = 0u64;

    for _ in 0..iterations {
        // Quantize
        let quant_start = Instant::now();
        for t in 0..n_tokens {
            quantize_row_q8_k(
                &f32_input[t * hidden_size..(t + 1) * hidden_size],
                &mut q8k_input[t * nb..(t + 1) * nb],
            );
        }
        total_quant_ns += quant_start.elapsed().as_nanos() as u64;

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
        total_gemm_ns += gemm_start.elapsed().as_nanos() as u64;
    }

    let avg_quant_ms = total_quant_ns as f64 / iterations as f64 / 1_000_000.0;
    let avg_gemm_ms = total_gemm_ns as f64 / iterations as f64 / 1_000_000.0;
    let flops = 2.0
        * 2.0
        * intermediate_size as f64
        * hidden_size as f64
        * n_tokens as f64;
    let gflops = flops / (avg_gemm_ms * 1e6);

    println!("Quantization: {:.2} ms", avg_quant_ms);
    println!("GEMMs: {:.2} ms ({:.1} GFLOPS)", avg_gemm_ms, gflops);

    // Test 2: With graph executor
    println!("\n=== Test 2: Quantize + Graph GEMMs ===");
    let graph =
        infer_train::backend::thread_pool::GraphExecutor::new(n_threads);

    let mut total_graph_ns = 0u64;
    for _ in 0..iterations {
        // Quantize
        for t in 0..n_tokens {
            quantize_row_q8_k(
                &f32_input[t * hidden_size..(t + 1) * hidden_size],
                &mut q8k_input[t * nb..(t + 1) * nb],
            );
        }

        // Graph GEMMs
        let start = Instant::now();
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
        total_graph_ns += start.elapsed().as_nanos() as u64;
    }

    let avg_graph_ms = total_graph_ns as f64 / iterations as f64 / 1_000_000.0;
    let gflops_graph = flops / (avg_graph_ms * 1e6);
    println!(
        "Graph GEMMs: {:.2} ms ({:.1} GFLOPS)",
        avg_graph_ms, gflops_graph
    );

    // Compare with prefill measurement
    println!("\n=== Comparison ===");
    println!("Our test: {:.1} GFLOPS", gflops);
    println!("Prefill measurement: 378 GFLOPS");
    let llama_ms_per_layer = 1.64 * 1000.0 / 28.0; // total ms / layers
    let llama_gflops = flops / (llama_ms_per_layer * 1e6);
    println!("reference: 312 t/s => {:.1} GFLOPS equivalent", llama_gflops);
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {}

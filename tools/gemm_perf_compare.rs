//! Compare our GEMM performance with reference
use std::time::Instant;

fn main() {
    // Qwen-1.5B gate_proj dimensions
    let in_features = 1536;
    let out_features = 8960;
    let n_tokens = 512;
    let nb = in_features / 256;
    let n_threads = 8;

    println!("=== GEMM Performance Comparison ===");
    println!(
        "in_features: {}, out_features: {}, n_tokens: {}",
        in_features, out_features, n_tokens
    );

    // Create test data
    let input: Vec<infer_train::types::BlockQ8_K> =
        vec![unsafe { std::mem::zeroed() }; n_tokens * nb];

    // Repack input
    let input_interleaved =
        infer_train::backend::arm::repack::repack_input_q8_k(
            &input,
            n_tokens,
            in_features,
        );

    // Create test weight (Q5_K format)
    let weight: Vec<infer_train::types::BlockQ5_K> =
        vec![unsafe { std::mem::zeroed() }; out_features * nb];

    // Repack weight
    let weight_interleaved =
        infer_train::backend::arm::repack::repack_weight_q5_k(
            &weight,
            out_features,
            in_features,
        );

    // Output buffer
    let mut output: Vec<f32> = vec![0.0; n_tokens * out_features];

    // Warmup
    for _ in 0..3 {
        unsafe {
            infer_train::backend::arm::interleaved_gemm::gemm_q5_k_x8_q8_k_x4(
                &weight_interleaved,
                &input_interleaved,
                &mut output,
                out_features,
                in_features,
                n_tokens,
                n_threads,
            );
        }
    }

    // Benchmark
    let iterations = 50;
    let start = Instant::now();
    for _ in 0..iterations {
        unsafe {
            infer_train::backend::arm::interleaved_gemm::gemm_q5_k_x8_q8_k_x4(
                &weight_interleaved,
                &input_interleaved,
                &mut output,
                out_features,
                in_features,
                n_tokens,
                n_threads,
            );
        }
        std::hint::black_box(&output);
    }
    let gemm_time = start.elapsed().as_micros() as f64 / iterations as f64;

    // Calculate GFLOPS
    // GEMM FLOPs = 2 * M * N * K
    let flops =
        2.0 * (out_features as f64) * (in_features as f64) * (n_tokens as f64);
    let gflops = flops / (gemm_time * 1000.0);

    println!("\nResults:");
    println!("GEMM time: {:.2} µs", gemm_time);
    println!("GFLOPS: {:.1}", gflops);
    println!(
        "GEMM time per layer (gate+up+down): {:.2} µs",
        gemm_time * 2.0 + gemm_time * 5.83
    ); // down_proj is ~5.83x bigger

    // Calculate total FFN GEMM time for 28 layers
    // gate_up: 2 * gemm_time (shared input)
    // down: different dimensions, need to test separately
    println!("Total GEMM 28 layers: {:.2} ms", gemm_time * 28.0 * 3.0 / 1000.0);
}

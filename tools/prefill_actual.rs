// Test GEMM with actual model dimensions
use infer_train::backend::arm::gemm;
use infer_train::types::{BlockQ5_K, BlockQ8_K, QK_K};
use std::time::Instant;

fn zero_q8k() -> BlockQ8_K {
    BlockQ8_K { d: 0.0, qs: [0i8; 256], bsums: [0i16; 16] }
}

fn main() {
    // Model dimensions from metadata
    let hidden_size = 1536;
    let intermediate_size = 8960;
    let n_tokens = 128;
    let n_threads = 8;

    let nb = hidden_size / QK_K;

    println!("Testing Gate projection:");
    println!("  in_features: {}, out_features: {}", hidden_size, intermediate_size);
    println!("  n_tokens: {}, n_threads: {}", n_tokens, n_threads);

    // Create weight
    let weight = vec![0u8; intermediate_size * nb * std::mem::size_of::<BlockQ5_K>()];
    let input = vec![zero_q8k(); n_tokens * nb];
    let mut output = vec![0.0f32; n_tokens * intermediate_size];

    // Warmup
    for _ in 0..5 {
        gemm::mul_mat_q5_k(&weight, 0, &input, &mut output,
            intermediate_size, hidden_size, n_tokens, n_threads).unwrap();
    }

    // Benchmark
    let iterations = 20;
    let start = Instant::now();
    for _ in 0..iterations {
        gemm::mul_mat_q5_k(&weight, 0, &input, &mut output,
            intermediate_size, hidden_size, n_tokens, n_threads).unwrap();
    }
    let elapsed = start.elapsed();
    let ms = elapsed.as_nanos() as f64 / iterations as f64 / 1_000_000.0;
    let flops = 2.0 * intermediate_size as f64 * hidden_size as f64 * n_tokens as f64;
    let gflops = flops / (ms * 1_000_000.0);

    println!("\nResults:");
    println!("  Time: {:.2} ms", ms);
    println!("  GFLOPS: {:.1}", gflops);
}

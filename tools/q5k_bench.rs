// Benchmark Q5_K GEMM performance
use infer_train::backend::arm::{gemm, linear, quant};
use infer_train::types::{BlockQ5_K, BlockQ8_K, QK_K};
use std::time::Instant;

fn zero_q8k() -> BlockQ8_K {
    BlockQ8_K { d: 0.0, qs: [0i8; 256], bsums: [0i16; 16] }
}

fn main() {
    // Test with actual model dimensions (DeepSeek-R1-Distill-Qwen-1.5B)
    // hidden_size = 1536, intermediate_size = 8960
    let hidden_size = 1536;
    let intermediate_size = 8960;
    let n_tokens = 512;
    let n_threads = 8;

    let nb = hidden_size / QK_K;

    println!("Testing Q5_K GEMM with model dimensions:");
    println!(
        "  hidden_size: {}, intermediate_size: {}",
        hidden_size, intermediate_size
    );
    println!("  n_tokens: {}, n_threads: {}", n_tokens, n_threads);

    // Gate projection: intermediate_size x hidden_size
    let gate_weight =
        vec![0u8; intermediate_size * nb * std::mem::size_of::<BlockQ5_K>()];
    let input = vec![zero_q8k(); n_tokens * nb];
    let mut output = vec![0.0f32; n_tokens * intermediate_size];

    // Warmup
    for _ in 0..5 {
        gemm::mul_mat_q5_k(
            &gate_weight,
            0,
            &input,
            &mut output,
            intermediate_size,
            hidden_size,
            n_tokens,
            n_threads,
        )
        .unwrap();
    }

    // Benchmark
    let iterations = 20;
    let start = Instant::now();
    for _ in 0..iterations {
        gemm::mul_mat_q5_k(
            &gate_weight,
            0,
            &input,
            &mut output,
            intermediate_size,
            hidden_size,
            n_tokens,
            n_threads,
        )
        .unwrap();
    }
    let elapsed = start.elapsed();
    let ms = elapsed.as_nanos() as f64 / iterations as f64 / 1_000_000.0;
    let flops =
        2.0 * intermediate_size as f64 * hidden_size as f64 * n_tokens as f64;
    let gflops = flops / (ms * 1_000_000.0);

    println!("\nGate projection ({} x {}):", intermediate_size, hidden_size);
    println!("  Time: {:.2} ms", ms);
    println!("  GFLOPS: {:.1}", gflops);

    // QKV projection: hidden_size x hidden_size
    let qkv_weight =
        vec![0u8; hidden_size * nb * std::mem::size_of::<BlockQ5_K>()];
    let mut qkv_output = vec![0.0f32; n_tokens * hidden_size];

    // Warmup
    for _ in 0..5 {
        gemm::mul_mat_q5_k(
            &qkv_weight,
            0,
            &input,
            &mut qkv_output,
            hidden_size,
            hidden_size,
            n_tokens,
            n_threads,
        )
        .unwrap();
    }

    // Benchmark
    let start = Instant::now();
    for _ in 0..iterations {
        gemm::mul_mat_q5_k(
            &qkv_weight,
            0,
            &input,
            &mut qkv_output,
            hidden_size,
            hidden_size,
            n_tokens,
            n_threads,
        )
        .unwrap();
    }
    let elapsed = start.elapsed();
    let ms = elapsed.as_nanos() as f64 / iterations as f64 / 1_000_000.0;
    let flops = 2.0 * hidden_size as f64 * hidden_size as f64 * n_tokens as f64;
    let gflops = flops / (ms * 1_000_000.0);

    println!("\nQKV projection ({} x {}):", hidden_size, hidden_size);
    println!("  Time: {:.2} ms", ms);
    println!("  GFLOPS: {:.1}", gflops);
}

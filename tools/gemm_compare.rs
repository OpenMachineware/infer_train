//! GEMM comparison benchmark for Qwen3-0.6B dimensions
use infer_train::backend::arm::gemm;
use infer_train::types::{BlockQ5_K, BlockQ6_K, BlockQ8_K, QK_K};
use std::time::Instant;

fn zero_q8k() -> BlockQ8_K {
    BlockQ8_K { d: 0.0, qs: [0i8; 256], bsums: [0i16; 16] }
}

fn main() {
    // Qwen3-0.6B dimensions
    let hidden_size = 1024;
    let intermediate_size = 3072;
    let n_tokens = 512;
    let n_threads = 8;

    println!("=== infer_train GEMM Benchmark (Qwen3-0.6B) ===");
    println!(
        "hidden_size: {}, intermediate_size: {}",
        hidden_size, intermediate_size
    );
    println!("n_tokens: {}, n_threads: {}\n", n_tokens, n_threads);

    let iterations = 20;
    let nb = hidden_size / QK_K;

    // Q5_K: Q projection (hidden_size x hidden_size)
    let q_weight =
        vec![0u8; hidden_size * nb * std::mem::size_of::<BlockQ5_K>()];
    let input = vec![zero_q8k(); n_tokens * nb];
    let mut output = vec![0.0f32; n_tokens * hidden_size];

    // Warmup
    for _ in 0..5 {
        gemm::mul_mat_q5_k(
            &q_weight,
            0,
            &input,
            &mut output,
            hidden_size,
            hidden_size,
            n_tokens,
            n_threads,
        )
        .unwrap();
    }

    let start = Instant::now();
    for _ in 0..iterations {
        gemm::mul_mat_q5_k(
            &q_weight,
            0,
            &input,
            &mut output,
            hidden_size,
            hidden_size,
            n_tokens,
            n_threads,
        )
        .unwrap();
    }
    let ms =
        start.elapsed().as_nanos() as f64 / iterations as f64 / 1_000_000.0;
    let gflops =
        2.0 * hidden_size as f64 * hidden_size as f64 * n_tokens as f64
            / (ms * 1_000_000.0);
    println!(
        "Q5_K Q projection ({} x {}): {:.2} ms, {:.1} GFLOPS",
        hidden_size, hidden_size, ms, gflops
    );

    // Q5_K: Gate projection (intermediate_size x hidden_size)
    let gate_weight =
        vec![0u8; intermediate_size * nb * std::mem::size_of::<BlockQ5_K>()];
    let mut gate_output = vec![0.0f32; n_tokens * intermediate_size];

    for _ in 0..5 {
        gemm::mul_mat_q5_k(
            &gate_weight,
            0,
            &input,
            &mut gate_output,
            intermediate_size,
            hidden_size,
            n_tokens,
            n_threads,
        )
        .unwrap();
    }

    let start = Instant::now();
    for _ in 0..iterations {
        gemm::mul_mat_q5_k(
            &gate_weight,
            0,
            &input,
            &mut gate_output,
            intermediate_size,
            hidden_size,
            n_tokens,
            n_threads,
        )
        .unwrap();
    }
    let ms =
        start.elapsed().as_nanos() as f64 / iterations as f64 / 1_000_000.0;
    let gflops =
        2.0 * intermediate_size as f64 * hidden_size as f64 * n_tokens as f64
            / (ms * 1_000_000.0);
    println!(
        "Q5_K Gate projection ({} x {}): {:.2} ms, {:.1} GFLOPS",
        intermediate_size, hidden_size, ms, gflops
    );

    // Q6_K: Down projection (hidden_size x intermediate_size)
    let nb_inter = intermediate_size / QK_K;
    let down_weight =
        vec![0u8; hidden_size * nb_inter * std::mem::size_of::<BlockQ6_K>()];
    let ffn_input = vec![zero_q8k(); n_tokens * nb_inter];
    let mut down_output = vec![0.0f32; n_tokens * hidden_size];

    for _ in 0..5 {
        gemm::mul_mat_q6_k(
            &down_weight,
            0,
            &ffn_input,
            &mut down_output,
            hidden_size,
            intermediate_size,
            n_tokens,
            n_threads,
        )
        .unwrap();
    }

    let start = Instant::now();
    for _ in 0..iterations {
        gemm::mul_mat_q6_k(
            &down_weight,
            0,
            &ffn_input,
            &mut down_output,
            hidden_size,
            intermediate_size,
            n_tokens,
            n_threads,
        )
        .unwrap();
    }
    let ms =
        start.elapsed().as_nanos() as f64 / iterations as f64 / 1_000_000.0;
    let gflops =
        2.0 * hidden_size as f64 * intermediate_size as f64 * n_tokens as f64
            / (ms * 1_000_000.0);
    println!(
        "Q6_K Down projection ({} x {}): {:.2} ms, {:.1} GFLOPS",
        hidden_size, intermediate_size, ms, gflops
    );
}

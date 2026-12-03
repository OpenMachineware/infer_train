// Compare mul_mat_q5_k vs mul_mat_q5_k_parallel_safe performance
use infer_train::backend::arm::gemm;
use infer_train::types::{BlockQ5_K, BlockQ8_K, QK_K};
use std::time::Instant;

fn main() {
    let hidden_size = 1536;
    let intermediate_size = 8960;
    let n_tokens = 512;
    let n_threads = 8;

    let nb_intermediate = intermediate_size / QK_K;

    println!("GEMM comparison for down_proj dimensions:");
    println!(
        "  hidden_size: {}, intermediate_size: {}",
        hidden_size, intermediate_size
    );
    println!("  n_tokens: {}, n_threads: {}", n_tokens, n_threads);

    // Down weight: hidden_size x intermediate_size
    let down_weight =
        vec![
            0u8;
            hidden_size * nb_intermediate * std::mem::size_of::<BlockQ5_K>()
        ];

    // Q8_K input (already quantized)
    let input_q8k = vec![
        BlockQ8_K { d: 0.0, qs: [0i8; 256], bsums: [0i16; 16] };
        n_tokens * nb_intermediate
    ];

    // Output
    let mut output = vec![0.0f32; n_tokens * hidden_size];

    // Warmup
    for _ in 0..5 {
        let _ = gemm::mul_mat_q5_k(
            &down_weight,
            0,
            &input_q8k,
            &mut output,
            hidden_size,
            intermediate_size,
            n_tokens,
            n_threads,
        );
        let _ = gemm::mul_mat_q5_k_parallel_safe(
            &down_weight,
            0,
            &input_q8k,
            &mut output,
            hidden_size,
            intermediate_size,
            n_tokens,
            n_threads,
        );
    }

    // Benchmark mul_mat_q5_k
    let iterations = 20;
    let start = Instant::now();
    for _ in 0..iterations {
        let _ = gemm::mul_mat_q5_k(
            &down_weight,
            0,
            &input_q8k,
            &mut output,
            hidden_size,
            intermediate_size,
            n_tokens,
            n_threads,
        );
    }
    let time_q5k =
        start.elapsed().as_nanos() as f64 / iterations as f64 / 1_000_000.0;

    // Benchmark mul_mat_q5_k_parallel_safe
    let start = Instant::now();
    for _ in 0..iterations {
        let _ = gemm::mul_mat_q5_k_parallel_safe(
            &down_weight,
            0,
            &input_q8k,
            &mut output,
            hidden_size,
            intermediate_size,
            n_tokens,
            n_threads,
        );
    }
    let time_parallel_safe =
        start.elapsed().as_nanos() as f64 / iterations as f64 / 1_000_000.0;

    println!("\nGEMM only (Q8_K input, no quantization):");
    println!("  mul_mat_q5_k:            {:.2} ms", time_q5k);
    println!("  mul_mat_q5_k_parallel_safe: {:.2} ms", time_parallel_safe);
    println!("  Speedup: {:.2}x", time_q5k / time_parallel_safe);
}

// Benchmark down_proj performance with quantization
use infer_train::backend::arm::{gemm, linear, quant};
use infer_train::types::{BlockQ5_K, BlockQ8_K, QK_K};
use std::time::Instant;

fn main() {
    // Down projection dimensions: hidden_size x intermediate_size
    // Qwen3-0.6B: 1536 x 8960
    let hidden_size = 1536;
    let intermediate_size = 8960;
    let n_tokens = 256;
    let n_threads = 8;

    let nb_intermediate = intermediate_size / QK_K;
    let nb_hidden = hidden_size / QK_K;

    println!("Testing down_proj dimensions:");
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

    // F32 input (gate output)
    let gate_f32 = vec![1.0f32; n_tokens * intermediate_size];

    // Output
    let mut output = vec![0.0f32; n_tokens * hidden_size];

    // Test 1: Quantize + GEMM separately
    let mut quant_buf =
        vec![
            BlockQ8_K { d: 0.0, qs: [0i8; 256], bsums: [0i16; 16] };
            n_tokens * nb_intermediate
        ];

    // Warmup
    for _ in 0..5 {
        // Quantize
        for t in 0..n_tokens {
            quant::quantize_q8_k(
                &gate_f32[t * intermediate_size..(t + 1) * intermediate_size],
                &mut quant_buf[t * nb_intermediate..(t + 1) * nb_intermediate],
            );
        }
        // GEMM
        gemm::mul_mat_q5_k(
            &down_weight,
            0,
            &quant_buf,
            &mut output,
            hidden_size,
            intermediate_size,
            n_tokens,
            n_threads,
        )
        .unwrap();
    }

    // Benchmark
    let iterations = 20;
    let mut total_quant_ms = 0.0;
    let mut total_gemm_ms = 0.0;

    for _ in 0..iterations {
        let start = Instant::now();
        for t in 0..n_tokens {
            quant::quantize_q8_k(
                &gate_f32[t * intermediate_size..(t + 1) * intermediate_size],
                &mut quant_buf[t * nb_intermediate..(t + 1) * nb_intermediate],
            );
        }
        total_quant_ms += start.elapsed().as_nanos() as f64 / 1_000_000.0;

        let start = Instant::now();
        gemm::mul_mat_q5_k(
            &down_weight,
            0,
            &quant_buf,
            &mut output,
            hidden_size,
            intermediate_size,
            n_tokens,
            n_threads,
        )
        .unwrap();
        total_gemm_ms += start.elapsed().as_nanos() as f64 / 1_000_000.0;
    }

    println!("\nSeparate quantize + GEMM:");
    println!("  Quantize: {:.2} ms", total_quant_ms / iterations as f64);
    println!("  GEMM: {:.2} ms", total_gemm_ms / iterations as f64);
    println!(
        "  Total: {:.2} ms",
        (total_quant_ms + total_gemm_ms) / iterations as f64
    );

    // Test 2: Using linear_f32_batch
    let mut output2 = vec![0.0f32; n_tokens * hidden_size];
    let mut quant_buf2 =
        vec![
            BlockQ8_K { d: 0.0, qs: [0i8; 256], bsums: [0i16; 16] };
            n_tokens * nb_intermediate
        ];

    // Warmup
    for _ in 0..5 {
        linear::linear_f32_batch(
            &gate_f32,
            &down_weight,
            infer_train::types::QuantType::Q5_K,
            0,
            &mut output2,
            hidden_size,
            intermediate_size,
            n_tokens,
            n_threads,
            &mut Vec::new(),
            &mut quant_buf2,
        )
        .unwrap();
    }

    // Benchmark
    let start = Instant::now();
    for _ in 0..iterations {
        linear::linear_f32_batch(
            &gate_f32,
            &down_weight,
            infer_train::types::QuantType::Q5_K,
            0,
            &mut output2,
            hidden_size,
            intermediate_size,
            n_tokens,
            n_threads,
            &mut Vec::new(),
            &mut quant_buf2,
        )
        .unwrap();
    }
    let total_ms =
        start.elapsed().as_nanos() as f64 / iterations as f64 / 1_000_000.0;

    println!("\nlinear_f32_batch:");
    println!("  Total: {:.2} ms", total_ms);
}

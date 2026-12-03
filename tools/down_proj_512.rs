// Benchmark down_proj with 512 tokens
use infer_train::backend::arm::{gemm, quant};
use infer_train::types::{BlockQ5_K, BlockQ8_K, QK_K};
use std::time::Instant;

fn main() {
    let hidden_size = 1536;
    let intermediate_size = 8960;
    let n_tokens = 512;
    let n_threads = 8;

    let nb_intermediate = intermediate_size / QK_K;

    println!("Down_proj benchmark (512 tokens):");
    println!(
        "  hidden_size: {}, intermediate_size: {}",
        hidden_size, intermediate_size
    );

    let down_weight =
        vec![
            0u8;
            hidden_size * nb_intermediate * std::mem::size_of::<BlockQ5_K>()
        ];
    let gate_f32 = vec![1.0f32; n_tokens * intermediate_size];
    let mut output = vec![0.0f32; n_tokens * hidden_size];
    let mut quant_buf =
        vec![
            BlockQ8_K { d: 0.0, qs: [0i8; 256], bsums: [0i16; 16] };
            n_tokens * nb_intermediate
        ];

    // Warmup
    for _ in 0..5 {
        for t in 0..n_tokens {
            quant::quantize_q8_k(
                &gate_f32[t * intermediate_size..(t + 1) * intermediate_size],
                &mut quant_buf[t * nb_intermediate..(t + 1) * nb_intermediate],
            );
        }
        let _ = gemm::mul_mat_q5_k_parallel_safe(
            &down_weight,
            0,
            &quant_buf,
            &mut output,
            hidden_size,
            intermediate_size,
            n_tokens,
            n_threads,
        );
    }

    // Benchmark
    let iterations = 10;
    let mut total_quant = 0.0;
    let mut total_gemm = 0.0;

    for _ in 0..iterations {
        let start = Instant::now();
        for t in 0..n_tokens {
            quant::quantize_q8_k(
                &gate_f32[t * intermediate_size..(t + 1) * intermediate_size],
                &mut quant_buf[t * nb_intermediate..(t + 1) * nb_intermediate],
            );
        }
        total_quant += start.elapsed().as_nanos() as f64 / 1_000_000.0;

        let start = Instant::now();
        let _ = gemm::mul_mat_q5_k_parallel_safe(
            &down_weight,
            0,
            &quant_buf,
            &mut output,
            hidden_size,
            intermediate_size,
            n_tokens,
            n_threads,
        );
        total_gemm += start.elapsed().as_nanos() as f64 / 1_000_000.0;
    }

    println!("\nResults (per iteration):");
    println!("  Quantize: {:.2} ms", total_quant / iterations as f64);
    println!("  GEMM:     {:.2} ms", total_gemm / iterations as f64);
    println!(
        "  Total:    {:.2} ms",
        (total_quant + total_gemm) / iterations as f64
    );
    println!("\nPer-layer estimate (28 layers):");
    println!(
        "  Total:    {:.2} ms",
        (total_quant + total_gemm) / iterations as f64 * 28.0
    );
}

// Benchmark GEMM across different batch sizes for Q5_K
use infer_train::backend::arm::gemm;
use infer_train::types::{BlockQ5_K, BlockQ8_K, QK_K};
use std::time::Instant;

fn zero_q8k() -> BlockQ8_K {
    BlockQ8_K { d: 1.0, qs: [1i8; 256], bsums: [256i16; 16] }
}

fn main() {
    // Test with model dimensions
    let hidden_size = 1536;
    let intermediate_size = 8960;
    let n_threads = 8;
    let nb = hidden_size / QK_K;

    println!(
        "Q5_K GEMM Benchmark (gate projection: {} x {})",
        intermediate_size, hidden_size
    );
    println!("n_threads: {}", n_threads);

    let gate_weight =
        vec![0u8; intermediate_size * nb * std::mem::size_of::<BlockQ5_K>()];

    for n_tokens in [16, 32, 64, 128, 256, 512, 1024] {
        let input = vec![zero_q8k(); n_tokens * nb];
        let mut output = vec![0.0f32; n_tokens * intermediate_size];

        // Warmup
        for _ in 0..3 {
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
        let iterations = if n_tokens <= 128 { 50 } else { 20 };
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
        let flops = 2.0
            * intermediate_size as f64
            * hidden_size as f64
            * n_tokens as f64;
        let gflops = flops / (ms * 1_000_000.0);

        println!(
            "  n_tokens={:4}: {:.2} ms ({:.0} GFLOPS)",
            n_tokens, ms, gflops
        );
    }
}

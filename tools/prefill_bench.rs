// Benchmark prefill GEMM performance with quantization
use infer_train::backend::arm::{gemm, linear, quant};
use infer_train::types::{BlockQ4_K, BlockQ5_K, BlockQ8_K, QK_K};
use std::time::Instant;

fn zero_q8k() -> BlockQ8_K {
    BlockQ8_K { d: 0.0, qs: [0i8; 256], bsums: [0i16; 16] }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let use_actual = args.iter().any(|a| a == "--actual");

    if use_actual {
        // Test with actual model dimensions (DeepSeek-R1-Distill-Qwen-1.5B)
        // hidden_size = 1536, intermediate_size = 8960
        let hidden_size = 1536;
        let intermediate_size = 8960;
        let n_tokens = 128;
        let n_threads = 8;

        let nb = hidden_size / QK_K;

        println!("Testing with ACTUAL model dimensions:");
        println!(
            "  hidden_size: {}, intermediate_size: {}",
            hidden_size, intermediate_size
        );
        println!("  n_tokens: {}, n_threads: {}", n_tokens, n_threads);

        // Gate projection: intermediate_size x hidden_size
        let gate_weight =
            vec![
                0u8;
                intermediate_size * nb * std::mem::size_of::<BlockQ5_K>()
            ];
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
        let flops = 2.0
            * intermediate_size as f64
            * hidden_size as f64
            * n_tokens as f64;
        let gflops = flops / (ms * 1_000_000.0);

        println!(
            "\nGate projection ({} x {}):",
            intermediate_size, hidden_size
        );
        println!("  Time: {:.2} ms", ms);
        println!("  GFLOPS: {:.1}", gflops);

        // QKV projection: hidden_size x hidden_size (n_heads * head_dim)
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
        let flops =
            2.0 * hidden_size as f64 * hidden_size as f64 * n_tokens as f64;
        let gflops = flops / (ms * 1_000_000.0);

        println!("\nQKV projection ({} x {}):", hidden_size, hidden_size);
        println!("  Time: {:.2} ms", ms);
        println!("  GFLOPS: {:.1}", gflops);

        return;
    }

    let out_features = 4096;
    let in_features = 4096;
    let nb = in_features / QK_K;

    println!(
        "Prefill GEMM Benchmark (block-tiling with parallel quantization)"
    );
    println!("out_features: {}, in_features: {}", out_features, in_features);

    let weights =
        vec![0u8; out_features * nb * std::mem::size_of::<BlockQ4_K>()];

    // Test different batch sizes
    let token_sizes = if args.iter().any(|a| a == "--full") {
        vec![16, 32, 64, 128, 256, 512]
    } else {
        vec![16, 32, 64, 128]
    };

    for n_tokens in token_sizes {
        // Test 1: Pre-quantized input (GEMM only)
        let input_q8k = vec![zero_q8k(); n_tokens * nb];
        let mut output = vec![0.0f32; n_tokens * out_features];

        // Warmup
        for _ in 0..10 {
            gemm::mul_mat_q4_k(
                &weights,
                0,
                &input_q8k,
                &mut output,
                out_features,
                in_features,
                n_tokens,
                8,
            );
        }

        // Benchmark GEMM only
        let iterations = 50;
        let start = Instant::now();
        for _ in 0..iterations {
            gemm::mul_mat_q4_k(
                &weights,
                0,
                &input_q8k,
                &mut output,
                out_features,
                in_features,
                n_tokens,
                8,
            );
        }
        let elapsed = start.elapsed();
        let gemm_ms =
            elapsed.as_nanos() as f64 / (iterations as f64) / 1_000_000.0;

        // Test 2: Full pipeline with quantization
        let input_f32 = vec![1.0f32; n_tokens * in_features];
        let mut quant_buf = vec![zero_q8k(); n_tokens * nb];
        let mut output2 = vec![0.0f32; n_tokens * out_features];

        // Warmup
        for _ in 0..5 {
            linear::linear_f32_batch(
                &input_f32,
                &weights,
                infer_train::types::QuantType::Q4_K,
                0,
                &mut output2,
                out_features,
                in_features,
                n_tokens,
                8,
                &mut Vec::new(),
                &mut quant_buf,
            )
            .unwrap();
        }

        // Benchmark full pipeline
        let start = Instant::now();
        for _ in 0..iterations {
            linear::linear_f32_batch(
                &input_f32,
                &weights,
                infer_train::types::QuantType::Q4_K,
                0,
                &mut output2,
                out_features,
                in_features,
                n_tokens,
                8,
                &mut Vec::new(),
                &mut quant_buf,
            )
            .unwrap();
        }
        let elapsed = start.elapsed();
        let full_ms =
            elapsed.as_nanos() as f64 / (iterations as f64) / 1_000_000.0;

        // Calculate GFLOPS
        let flops =
            2.0 * out_features as f64 * in_features as f64 * n_tokens as f64;
        let gemm_gflops = flops / (gemm_ms * 1_000_000.0);
        let full_gflops = flops / (full_ms * 1_000_000.0);

        println!(
            "  n_tokens={}: GEMM={:.2}ms ({:.1} GFLOPS), Full={:.2}ms ({:.1} GFLOPS)",
            n_tokens, gemm_ms, gemm_gflops, full_ms, full_gflops
        );
    }
}

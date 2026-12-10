// Compare kernel performance vs actual prefill performance
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::gemm::mul_mat_q5_k;
#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::quant::quantize_row_q8_k;
#[cfg(target_arch = "aarch64")]
use infer_train::types::{BlockQ8_K, QK_K};

#[cfg(target_arch = "aarch64")]
fn main() {
    let hidden_size = 1536;
    let intermediate_size = 8960;
    let n_tokens = 512;
    let n_threads = 8;
    let nb = hidden_size / QK_K;

    println!("=== Kernel vs Prefill Performance ===");
    println!(
        "Shape: {}x{} x {}x{}",
        intermediate_size, hidden_size, hidden_size, n_tokens
    );

    // Create data
    const Q5_K_BLOCK_SIZE: usize = 176;
    let weight_size = intermediate_size * nb * Q5_K_BLOCK_SIZE;
    let weight: Vec<u8> =
        (0..weight_size).map(|i| ((i * 7 + 13) % 256) as u8).collect();

    // Quantized input
    let input: Vec<BlockQ8_K> = (0..n_tokens * nb)
        .map(|i| BlockQ8_K {
            d: 1.0,
            qs: core::array::from_fn(|j| ((i * 17 + j * 3 + 5) % 256) as i8),
            bsums: core::array::from_fn(|j| ((i + j) % 100) as i16),
        })
        .collect();

    let mut output = vec![0.0f32; n_tokens * intermediate_size];

    let iterations = 10;

    // Test 1: Raw kernel performance
    println!("\n=== Test 1: Raw kernel (mul_mat_q5_k) ===");
    for _ in 0..3 {
        mul_mat_q5_k(
            &weight,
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

    let mut total_ns = 0u64;
    for _ in 0..iterations {
        let start = Instant::now();
        mul_mat_q5_k(
            &weight,
            0,
            &input,
            &mut output,
            intermediate_size,
            hidden_size,
            n_tokens,
            n_threads,
        )
        .unwrap();
        total_ns += start.elapsed().as_nanos() as u64;
    }
    let kernel_ms = total_ns as f64 / iterations as f64 / 1_000_000.0;
    let kernel_gflops =
        2.0 * intermediate_size as f64 * hidden_size as f64 * n_tokens as f64
            / (kernel_ms * 1e6);
    println!("Time: {:.2} ms, GFLOPS: {:.1}", kernel_ms, kernel_gflops);

    // Test 2: With quantization overhead
    println!("\n=== Test 2: With quantization ===");
    let f32_input: Vec<f32> = (0..n_tokens * hidden_size)
        .map(|i| ((i % 100) as f32 / 100.0))
        .collect();
    let mut q8k_input: Vec<BlockQ8_K> =
        vec![
            BlockQ8_K { d: 0.0, qs: [0i8; 256], bsums: [0i16; 16] };
            n_tokens * nb
        ];

    let mut total_quant_ns = 0u64;
    let mut total_gemm_ns = 0u64;

    for _ in 0..iterations {
        let quant_start = Instant::now();
        for t in 0..n_tokens {
            quantize_row_q8_k(
                &f32_input[t * hidden_size..(t + 1) * hidden_size],
                &mut q8k_input[t * nb..(t + 1) * nb],
            );
        }
        total_quant_ns += quant_start.elapsed().as_nanos() as u64;

        let gemm_start = Instant::now();
        mul_mat_q5_k(
            &weight,
            0,
            &q8k_input,
            &mut output,
            intermediate_size,
            hidden_size,
            n_tokens,
            n_threads,
        )
        .unwrap();
        total_gemm_ns += gemm_start.elapsed().as_nanos() as u64;
    }

    let quant_ms = total_quant_ns as f64 / iterations as f64 / 1_000_000.0;
    let gemm_ms = total_gemm_ns as f64 / iterations as f64 / 1_000_000.0;
    println!("Quantization: {:.2} ms", quant_ms);
    println!("GEMM: {:.2} ms, GFLOPS: {:.1}", gemm_ms, kernel_gflops);

    // Test 3: Two GEMMs (like gate_up_proj)
    println!("\n=== Test 3: Two GEMMs (gate_up_proj pattern) ===");
    let weight2: Vec<u8> =
        (0..weight_size).map(|i| ((i * 11 + 17) % 256) as u8).collect();
    let mut output2 = vec![0.0f32; n_tokens * intermediate_size];

    let mut total_ns = 0u64;
    for _ in 0..iterations {
        let start = Instant::now();
        mul_mat_q5_k(
            &weight,
            0,
            &q8k_input,
            &mut output,
            intermediate_size,
            hidden_size,
            n_tokens,
            n_threads,
        )
        .unwrap();
        mul_mat_q5_k(
            &weight2,
            0,
            &q8k_input,
            &mut output2,
            intermediate_size,
            hidden_size,
            n_tokens,
            n_threads,
        )
        .unwrap();
        total_ns += start.elapsed().as_nanos() as u64;
    }
    let two_gemm_ms = total_ns as f64 / iterations as f64 / 1_000_000.0;
    let two_gemm_gflops = 2.0
        * 2.0
        * intermediate_size as f64
        * hidden_size as f64
        * n_tokens as f64
        / (two_gemm_ms * 1e6);
    println!(
        "Two GEMMs: {:.2} ms, GFLOPS: {:.1}",
        two_gemm_ms, two_gemm_gflops
    );

    println!("\n=== Comparison ===");
    println!("Raw kernel: {:.1} GFLOPS", kernel_gflops);
    println!("Two GEMMs: {:.1} GFLOPS", two_gemm_gflops);
    println!("Prefill measurement: 370 GFLOPS");
    println!("reference CPU: 480 GFLOPS");

    if two_gemm_gflops < kernel_gflops * 0.9 {
        println!("\n*** Gap is in CALLING METHOD ***");
    } else {
        println!("\n*** Gap is in KERNEL ***");
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {}

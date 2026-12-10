// Q6_K vs Q5_K interleaved GEMM performance comparison
use infer_train::backend::arm::interleaved_gemm::{
    gemm_q5_k_x8_q8_k_x4, gemm_q6_k_8x4_q8_k_x4,
};
use infer_train::backend::arm::repack::{
    repack_input_q8_k, repack_weight_q5_k, repack_weight_q6_k,
};
use infer_train::types::{BlockQ5_K, BlockQ6_K, BlockQ8_K, QK_K};
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
fn main() {
    // Down projection dimensions: 3072 -> 1024
    let out_features = 1024usize;
    let in_features = 3072usize;
    let n_tokens = 512usize;
    let n_threads = 8;
    let nb = in_features / QK_K;

    println!("=== Q5_K vs Q6_K Interleaved GEMM ===");
    println!(
        "Shape: {}x{} x {}x{}",
        out_features, in_features, in_features, n_tokens
    );
    println!();

    // Create random Q5_K weights
    let q5_weights: Vec<BlockQ5_K> = (0..out_features * nb)
        .map(|i| BlockQ5_K {
            d: half::f16::from_f32(1.0).to_bits(),
            dmin: half::f16::from_f32(0.0).to_bits(),
            scales: core::array::from_fn(|j| ((i * 7 + j * 3) % 64) as u8),
            qh: core::array::from_fn(|j| ((i * 13 + j) % 256) as u8),
            qs: core::array::from_fn(|j| ((i * 17 + j * 5) % 256) as u8),
        })
        .collect();

    // Create random Q6_K weights
    let q6_weights: Vec<BlockQ6_K> = (0..out_features * nb)
        .map(|i| BlockQ6_K {
            d: half::f16::from_f32(1.0).to_bits(),
            ql: core::array::from_fn(|j| ((i * 17 + j * 5) % 256) as u8),
            qh: core::array::from_fn(|j| ((i * 13 + j) % 256) as u8),
            scales: core::array::from_fn(|j| ((i * 7 + j * 3) % 64) as i8),
        })
        .collect();

    // Create input
    let input: Vec<BlockQ8_K> = (0..n_tokens * nb)
        .map(|i| BlockQ8_K {
            d: 1.0,
            qs: core::array::from_fn(|j| ((i * 19 + j * 3) % 256) as i8),
            bsums: core::array::from_fn(|j| ((i + j) % 100) as i16),
        })
        .collect();

    let flops =
        2.0 * out_features as f64 * in_features as f64 * n_tokens as f64;

    // Test Q5_K
    println!("--- Q5_K Interleaved GEMM ---");
    let q5_interleaved =
        repack_weight_q5_k(&q5_weights, out_features, in_features);
    let input_interleaved = repack_input_q8_k(&input, n_tokens, in_features);
    let mut output = vec![0.0f32; out_features * n_tokens];

    // Warmup
    for _ in 0..3 {
        unsafe {
            gemm_q5_k_x8_q8_k_x4(
                &q5_interleaved,
                &input_interleaved,
                &mut output,
                out_features,
                in_features,
                n_tokens,
                n_threads,
            );
        }
    }

    // Measure
    let start = Instant::now();
    for _ in 0..10 {
        unsafe {
            gemm_q5_k_x8_q8_k_x4(
                &q5_interleaved,
                &input_interleaved,
                &mut output,
                out_features,
                in_features,
                n_tokens,
                n_threads,
            );
        }
    }
    let q5_time = start.elapsed().as_millis() as f64 / 10.0;
    println!(
        "  Time: {:.2} ms ({:.1} GFLOPS)",
        q5_time,
        flops / (q5_time * 1e6)
    );

    // Test Q6_K
    println!("\n--- Q6_K Interleaved GEMM ---");
    let q6_interleaved =
        repack_weight_q6_k(&q6_weights, out_features, in_features);

    // Warmup
    for _ in 0..3 {
        unsafe {
            gemm_q6_k_8x4_q8_k_x4(
                &q6_interleaved,
                &input_interleaved,
                &mut output,
                out_features,
                in_features,
                n_tokens,
                n_threads,
            );
        }
    }

    // Measure
    let start = Instant::now();
    for _ in 0..10 {
        unsafe {
            gemm_q6_k_8x4_q8_k_x4(
                &q6_interleaved,
                &input_interleaved,
                &mut output,
                out_features,
                in_features,
                n_tokens,
                n_threads,
            );
        }
    }
    let q6_time = start.elapsed().as_millis() as f64 / 10.0;
    println!(
        "  Time: {:.2} ms ({:.1} GFLOPS)",
        q6_time,
        flops / (q6_time * 1e6)
    );

    println!("\n--- Comparison ---");
    println!("  Q6_K / Q5_K: {:.2}x", q6_time / q5_time);
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark requires aarch64 architecture");
}

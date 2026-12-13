// Measure GEMM performance with and without repacking overhead

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::gemm::mul_mat_q5_k;
#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::interleaved_gemm::gemm_q5_k_x8_q8_k_x4;
#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::repack::{
    repack_input_q8_k, repack_weight_q5_k,
};
#[cfg(target_arch = "aarch64")]
use infer_train::types::{BlockQ5_K, BlockQ8_K, QK_K};

use std::time::Instant;

#[cfg(target_arch = "aarch64")]
fn create_q5_k_weights(
    out_features: usize,
    in_features: usize,
) -> Vec<BlockQ5_K> {
    let nb = in_features / QK_K;
    (0..out_features * nb)
        .map(|i| BlockQ5_K {
            d: half::f16::from_f32(1.0).to_bits(),
            dmin: half::f16::from_f32(0.0).to_bits(),
            scales: core::array::from_fn(|j| ((i * 7 + j * 3) % 64) as u8),
            qh: core::array::from_fn(|j| ((i * 13 + j) % 256) as u8),
            qs: core::array::from_fn(|j| ((i * 17 + j * 5) % 256) as u8),
        })
        .collect()
}

#[cfg(target_arch = "aarch64")]
fn create_q8_k_input(n_tokens: usize, in_features: usize) -> Vec<BlockQ8_K> {
    let nb = in_features / QK_K;
    (0..n_tokens * nb)
        .map(|i| BlockQ8_K {
            d: 1.0,
            qs: core::array::from_fn(|j| ((i * 19 + j * 3) % 256) as i8),
            bsums: core::array::from_fn(|j| ((i + j) % 100) as i16),
        })
        .collect()
}

#[cfg(target_arch = "aarch64")]
fn main() {
    // Qwen3-0.6B dimensions
    let out_features = 3072; // intermediate_size
    let in_features = 1024; // hidden_size
    let n_tokens = 512;
    let n_threads = 8;

    println!("=== GEMM Repacking Overhead Analysis ===");
    println!(
        "Shape: {}x{} x {}x{}",
        out_features, in_features, in_features, n_tokens
    );
    println!("Threads: {}", n_threads);
    println!();

    let weights = create_q5_k_weights(out_features, in_features);
    let input = create_q8_k_input(n_tokens, in_features);
    let mut output = vec![0.0f32; out_features * n_tokens];

    let nb = in_features / QK_K;
    let flops =
        2.0 * out_features as f64 * in_features as f64 * n_tokens as f64;

    // Convert weights to byte slice
    let weight_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(
            weights.as_ptr() as *const u8,
            weights.len() * std::mem::size_of::<BlockQ5_K>(),
        )
    };

    // Test 1: Standard GEMM (no repacking)
    println!("--- Standard GEMM (mul_mat_q5_k) ---");
    let iterations = 10;

    // Warmup
    for _ in 0..3 {
        let _ = mul_mat_q5_k(
            weight_bytes,
            0,
            &input,
            &mut output,
            out_features,
            in_features,
            n_tokens,
            n_threads,
        );
    }

    let mut total_time = 0u128;
    for _ in 0..iterations {
        let start = Instant::now();
        let _ = mul_mat_q5_k(
            weight_bytes,
            0,
            &input,
            &mut output,
            out_features,
            in_features,
            n_tokens,
            n_threads,
        );
        total_time += start.elapsed().as_micros();
    }
    let avg_time = total_time as f64 / iterations as f64;
    let gflops = flops / (avg_time * 1e3);
    println!("  Time: {:.2} ms", avg_time / 1000.0);
    println!("  GFLOPS: {:.1}", gflops);

    // Test 2: Interleaved GEMM with repacking (measure repacking separately)
    println!("\n--- Interleaved GEMM ---");

    // Measure weight repacking
    let start = Instant::now();
    let weights_interleaved =
        repack_weight_q5_k(&weights, out_features, in_features);
    let weight_repack_time = start.elapsed().as_micros();
    println!("  Weight repack: {:.2} ms", weight_repack_time as f64 / 1000.0);

    // Measure input repacking
    let start = Instant::now();
    let input_interleaved = repack_input_q8_k(&input, n_tokens, in_features);
    let input_repack_time = start.elapsed().as_micros();
    println!("  Input repack: {:.2} ms", input_repack_time as f64 / 1000.0);

    // Warmup
    for _ in 0..3 {
        unsafe {
            gemm_q5_k_x8_q8_k_x4(
                &weights_interleaved,
                &input_interleaved,
                &mut output,
                out_features,
                in_features,
                n_tokens,
                n_threads,
            );
        }
    }

    // Measure GEMM only
    let mut total_time = 0u128;
    for _ in 0..iterations {
        let start = Instant::now();
        unsafe {
            gemm_q5_k_x8_q8_k_x4(
                &weights_interleaved,
                &input_interleaved,
                &mut output,
                out_features,
                in_features,
                n_tokens,
                n_threads,
            );
        }
        total_time += start.elapsed().as_micros();
    }
    let avg_gemm_time = total_time as f64 / iterations as f64;
    let gflops = flops / (avg_gemm_time * 1e3);
    println!(
        "  GEMM only: {:.2} ms ({:.1} GFLOPS)",
        avg_gemm_time / 1000.0,
        gflops
    );

    let total_interleaved =
        weight_repack_time as f64 + input_repack_time as f64 + avg_gemm_time;
    println!("  Total (with repack): {:.2} ms", total_interleaved / 1000.0);
    println!("  Total GFLOPS: {:.1}", flops / (total_interleaved * 1e3));

    // Comparison
    println!("\n--- Comparison ---");
    println!("  Standard:        {:.2} ms", avg_time / 1000.0);
    println!("  Interleaved:     {:.2} ms (GEMM only)", avg_gemm_time / 1000.0);
    println!(
        "  Interleaved:     {:.2} ms (with repack)",
        total_interleaved / 1000.0
    );
    let speedup = avg_time / avg_gemm_time;
    println!("  Speedup (GEMM):  {:.2}x", speedup);
    let speedup_total = avg_time / total_interleaved;
    println!("  Speedup (total): {:.2}x", speedup_total);

    if speedup_total < 1.0 {
        println!(
            "\n  *** WARNING: Interleaved GEMM is SLOWER due to repacking overhead ***"
        );
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark requires aarch64 architecture");
}

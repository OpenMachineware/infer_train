// Benchmark: Compare current GEMV vs K-extent GEMV
use infer_train::backend::arm::gemv::{
    gemv_q5_k_transposed, gemv_q6_k_transposed,
};
use infer_train::types::{BlockQ5_K, BlockQ6_K, BlockQ8_K, QK_K};
use std::time::Instant;

fn main() {
    println!("=== GEMV K-extent vs Current Implementation ===\n");

    // Test decode sizes: 2048x1024 (Q projection)
    let in_features = 1024;
    let out_features = 2048;
    let nb = (in_features + QK_K - 1) / QK_K;
    let row_stride = nb * std::mem::size_of::<BlockQ5_K>();

    // Initialize weight data
    let mut weight_data: Vec<u8> = vec![0u8; out_features * row_stride];
    for (i, w) in weight_data.iter_mut().enumerate() {
        *w = ((i + 1) % 256) as u8;
    }

    // Initialize input
    let mut input_q8k: Vec<BlockQ8_K> = vec![unsafe { std::mem::zeroed() }; nb];
    for i in 0..nb {
        input_q8k[i].d = 1.0;
        for j in 0..256 {
            input_q8k[i].qs[j] = ((i + j) % 64) as i8;
        }
        for j in 0..16 {
            input_q8k[i].bsums[j] = ((i + j) % 100) as i16;
        }
    }

    let mut output: Vec<f32> = vec![0.0; out_features];

    // Warmup
    for _ in 0..100 {
        unsafe {
            gemv_q5_k_transposed(
                &weight_data,
                row_stride,
                &input_q8k,
                &mut output,
                out_features,
                in_features,
                1, // single thread for decode
            );
        }
    }

    // Benchmark current implementation
    let n_iters = 1000;
    let start = Instant::now();
    for _ in 0..n_iters {
        unsafe {
            gemv_q5_k_transposed(
                &weight_data,
                row_stride,
                &input_q8k,
                &mut output,
                out_features,
                in_features,
                1,
            );
        }
    }
    let elapsed_current = start.elapsed();
    let us_current = elapsed_current.as_micros() as f64 / n_iters as f64;
    let gflops_current = (2.0 * out_features as f64 * in_features as f64)
        / (us_current * 1e-6)
        / 1e9;

    println!("Current GEMV Q5_K {}x{} (1 thread):", out_features, in_features);
    println!("  {:.2} us/iter  ({:.2} GFLOPS)", us_current, gflops_current);

    // Test K-extent implementation
    let start = Instant::now();
    for _ in 0..n_iters {
        unsafe {
            infer_train::backend::arm::gemv_k_extent::gemv_q5k_q8k_k_extent(
                &weight_data,
                row_stride,
                &input_q8k,
                &mut output,
                out_features,
            );
        }
    }
    let elapsed_kextent = start.elapsed();
    let us_kextent = elapsed_kextent.as_micros() as f64 / n_iters as f64;
    let gflops_kextent = (2.0 * out_features as f64 * in_features as f64)
        / (us_kextent * 1e-6)
        / 1e9;

    println!("K-extent GEMV Q5_K {}x{}:", out_features, in_features);
    println!("  {:.2} us/iter  ({:.2} GFLOPS)", us_kextent, gflops_kextent);

    // Compare
    let ratio = gflops_kextent / gflops_current;
    if ratio > 1.0 {
        println!("\nK-extent is {:.2}x faster", ratio);
    } else {
        println!("\nK-extent is {:.2}x slower", 1.0 / ratio);
    }

    // Test Q6_K
    println!("\n--- Q6_K ---");
    let row_stride_q6 = nb * std::mem::size_of::<BlockQ6_K>();
    let mut weight_q6: Vec<u8> = vec![0u8; out_features * row_stride_q6];

    let start = Instant::now();
    for _ in 0..n_iters {
        unsafe {
            gemv_q6_k_transposed(
                &weight_q6,
                row_stride_q6,
                &input_q8k,
                &mut output,
                out_features,
                in_features,
                1,
            );
        }
    }
    let elapsed = start.elapsed();
    let us = elapsed.as_micros() as f64 / n_iters as f64;
    let gflops =
        (2.0 * out_features as f64 * in_features as f64) / (us * 1e-6) / 1e9;
    println!("Current GEMV Q6_K: {:.2} us/iter  ({:.2} GFLOPS)", us, gflops);

    let start = Instant::now();
    for _ in 0..n_iters {
        unsafe {
            infer_train::backend::arm::gemv_k_extent::gemv_q6k_q8k_k_extent(
                &weight_q6,
                row_stride_q6,
                &input_q8k,
                &mut output,
                out_features,
            );
        }
    }
    let elapsed = start.elapsed();
    let us = elapsed.as_micros() as f64 / n_iters as f64;
    let gflops =
        (2.0 * out_features as f64 * in_features as f64) / (us * 1e-6) / 1e9;
    println!("K-extent GEMV Q6_K: {:.2} us/iter  ({:.2} GFLOPS)", us, gflops);
}

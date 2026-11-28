// Test GEMV threading and bandwidth
use infer_train::backend::arm::gemv;
use infer_train::types::{BlockQ5_K, BlockQ8_K, QK_K};
use std::time::Instant;

fn main() {
    // Warmup the global thread pool first
    warmup_pool();

    // Test different matrix sizes
    for &(hidden, out_feat, name) in &[
        (1536, 1536, "1.5B attention"), // 1.5B Q/K/V/O
        (1536, 8960, "1.5B ffn"),       // 1.5B FFN gate/up/down
        (4096, 4096, "7B attention"),   // 7B Q/K/V/O
        (4096, 22016, "7B ffn"),        // 7B FFN gate/up/down
    ] {
        test_gemv(hidden, out_feat, name);
    }
}

/// Warmup the thread pool to avoid cold-start overhead
fn warmup_pool() {
    let hidden = 256;
    let out_feat = 256;
    let nb = hidden / QK_K;
    let weight_stride = nb * std::mem::size_of::<BlockQ5_K>();
    let weight_size = out_feat * weight_stride;
    let weight_data = vec![0u8; weight_size];
    let input = vec![BlockQ8_K { d: 1.0, bsums: [0; 16], qs: [0; QK_K] }; nb];
    let mut output = vec![0.0f32; out_feat];

    // Warm up with all thread counts we'll test
    for n_threads in [1, 4, 8, 16] {
        for _ in 0..3 {
            unsafe {
                gemv::gemv_q5_k_transposed(
                    &weight_data,
                    weight_stride,
                    &input,
                    &mut output,
                    out_feat,
                    hidden,
                    n_threads,
                );
            }
        }
    }
}

fn test_gemv(hidden_size: usize, out_features: usize, name: &str) {
    let nb = hidden_size / QK_K;

    // Create fake weight data (transposed: each row is hidden_size)
    let weight_stride = nb * std::mem::size_of::<BlockQ5_K>();
    let weight_size = out_features * weight_stride;
    let mut weight_data = vec![0u8; weight_size];
    for i in 0..weight_data.len() {
        weight_data[i] = (i % 256) as u8;
    }

    // Create fake input
    let mut input =
        vec![BlockQ8_K { d: 1.0, bsums: [0; 16], qs: [0; QK_K] }; nb];
    for (i, blk) in input.iter_mut().enumerate() {
        blk.d = 1.0;
        blk.bsums = [0; 16];
        for j in 0..QK_K {
            blk.qs[j] = (i % 256) as i8;
        }
    }

    // Create output
    let mut output = vec![0.0f32; out_features];

    // Warmup
    for _ in 0..3 {
        unsafe {
            gemv::gemv_q5_k_transposed(
                &weight_data,
                weight_stride,
                &input,
                &mut output,
                out_features,
                hidden_size,
                1,
            );
        }
    }

    println!(
        "\n=== {} (hidden={}, out={}, weight={:.1}MB) ===",
        name,
        hidden_size,
        out_features,
        weight_size as f64 / 1e6
    );

    // Test with different thread counts
    for n_threads in [1, 4, 8, 16] {
        let start = Instant::now();
        let iterations = if weight_size > 10_000_000 { 3 } else { 10 };

        for _ in 0..iterations {
            unsafe {
                gemv::gemv_q5_k_transposed(
                    &weight_data,
                    weight_stride,
                    &input,
                    &mut output,
                    out_features,
                    hidden_size,
                    n_threads,
                );
            }
        }

        let elapsed = start.elapsed();
        let ms_per_iter = elapsed.as_secs_f64() * 1000.0 / iterations as f64;

        // Calculate bandwidth
        let weight_bytes = weight_size as f64;
        let bandwidth_gbs = weight_bytes / (ms_per_iter / 1000.0) / 1e9;

        println!(
            "n_threads={:2}: {:7.2} ms, {:6.1} GB/s",
            n_threads, ms_per_iter, bandwidth_gbs
        );
    }
}

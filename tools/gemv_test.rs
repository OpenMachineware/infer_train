// Test GEMV threading and bandwidth
use infer_train::backend::arm::gemv;
use infer_train::types::{BlockQ5_K, BlockQ8_K, QK_K};
use std::time::Instant;

fn main() {
    // Warmup the global thread pool
    println!("Warming up thread pool...");
    let hidden = 256;
    let out_feat = 256;
    let nb = hidden / QK_K;
    let weight_stride = nb * std::mem::size_of::<BlockQ5_K>();
    let weight_size = out_feat * weight_stride;
    let weight_data = vec![0u8; weight_size];
    let input = vec![BlockQ8_K { d: 1.0, bsums: [0; 16], qs: [0; QK_K] }; nb];
    let mut output = vec![0.0f32; out_feat];

    for n_threads in [1, 2, 4, 8, 16] {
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

    // Now run the actual test
    test_gemv(1536, 1536, "1.5B attention");
}

fn test_gemv(hidden_size: usize, out_features: usize, name: &str) {
    let nb = hidden_size / QK_K;
    let weight_stride = nb * std::mem::size_of::<BlockQ5_K>();
    let weight_size = out_features * weight_stride;
    let weight_data = vec![0u8; weight_size];
    let input = vec![BlockQ8_K { d: 1.0, bsums: [0; 16], qs: [0; QK_K] }; nb];
    let mut output = vec![0.0f32; out_features];

    println!(
        "\n=== {} (hidden={}, out={}) ===",
        name, hidden_size, out_features
    );

    for n_threads in [1, 4, 8] {
        let start = Instant::now();
        for _ in 0..10 {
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
        let ms_per_iter = elapsed.as_secs_f64() * 1000.0 / 10.0;
        let bandwidth_gbs = weight_size as f64 / (ms_per_iter / 1000.0) / 1e9;
        println!(
            "n_threads={:2}: {:7.2} ms, {:6.1} GB/s",
            n_threads, ms_per_iter, bandwidth_gbs
        );
    }
}

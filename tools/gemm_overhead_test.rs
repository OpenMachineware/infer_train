//! 测量 GEMM kernel vs 完整路径开销
use std::time::Instant;

fn main() {
    let in_features = 1536;
    let out_features = 8960;
    let n_tokens = 512;
    let n_threads = 8;
    let nb = in_features / 256;

    println!("=== GEMM Overhead Test ===");
    println!(
        "in_features: {}, out_features: {}, n_tokens: {}",
        in_features, out_features, n_tokens
    );

    // 创建测试数据
    let input: Vec<infer_train::types::BlockQ8_K> =
        vec![unsafe { std::mem::zeroed() }; n_tokens * nb];
    let weight: Vec<infer_train::types::BlockQ5_K> =
        vec![unsafe { std::mem::zeroed() }; out_features * nb];

    // 1. 测试纯 kernel 时间（无 repack）
    let weight_interleaved =
        infer_train::backend::arm::repack::repack_weight_q5_k(
            &weight,
            out_features,
            in_features,
        );
    let input_interleaved =
        infer_train::backend::arm::repack::repack_input_q8_k(
            &input,
            n_tokens,
            in_features,
        );
    let mut output: Vec<f32> = vec![0.0; n_tokens * out_features];

    // 预热
    for _ in 0..3 {
        unsafe {
            infer_train::backend::arm::interleaved_gemm::gemm_q5_k_x8_q8_k_x4(
                &weight_interleaved,
                &input_interleaved,
                &mut output,
                out_features,
                in_features,
                n_tokens,
                n_threads,
            );
        }
    }

    // 测量 kernel
    let iterations = 20;
    let start = Instant::now();
    for _ in 0..iterations {
        unsafe {
            infer_train::backend::arm::interleaved_gemm::gemm_q5_k_x8_q8_k_x4(
                &weight_interleaved,
                &input_interleaved,
                &mut output,
                out_features,
                in_features,
                n_tokens,
                n_threads,
            );
        }
        std::hint::black_box(&output);
    }
    let kernel_time = start.elapsed().as_micros() as f64 / iterations as f64;

    // 2. 测试 repack 时间
    let start = Instant::now();
    for _ in 0..iterations {
        let input_rep = infer_train::backend::arm::repack::repack_input_q8_k(
            &input,
            n_tokens,
            in_features,
        );
        std::hint::black_box(input_rep);
    }
    let repack_time = start.elapsed().as_micros() as f64 / iterations as f64;

    // 计算 GFLOPS
    let flops =
        2.0 * out_features as f64 * in_features as f64 * n_tokens as f64;
    let kernel_gflops = flops / (kernel_time * 1000.0);
    let total_gflops = flops / ((kernel_time + repack_time) * 1000.0);

    println!("\nResults:");
    println!(
        "Kernel time: {:.2} µs ({:.1} GFLOPS)",
        kernel_time, kernel_gflops
    );
    println!("Repack time: {:.2} µs", repack_time);
    println!(
        "Total time: {:.2} µs ({:.1} GFLOPS)",
        kernel_time + repack_time,
        total_gflops
    );
    println!(
        "\nPer layer (28): kernel {:.2} ms, total {:.2} ms",
        kernel_time * 28.0 / 1000.0,
        (kernel_time + repack_time) * 28.0 / 1000.0
    );
}

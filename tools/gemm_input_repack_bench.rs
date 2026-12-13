//! Benchmark input repack overhead vs GEMM computation
use std::time::Instant;

fn main() {
    // Typical prefill dimensions for Qwen-1.5B
    let hidden_size = 1536; // in_features for gate/up
    let intermediate_size = 8960; // in_features for down_proj
    let n_tokens = 512;

    println!("=== Input Repack Overhead Benchmark ===");
    println!(
        "hidden_size: {}, intermediate_size: {}, n_tokens: {}",
        hidden_size, intermediate_size, n_tokens
    );

    // Test gate/up input (hidden_size)
    let nb_gate = hidden_size / 256;
    let input_gate: Vec<infer_train::types::BlockQ8_K> =
        vec![unsafe { std::mem::zeroed() }; n_tokens * nb_gate];

    // Warmup
    for _ in 0..3 {
        let _ = infer_train::backend::arm::repack::repack_input_q8_k(
            &input_gate,
            n_tokens,
            hidden_size,
        );
    }

    let iterations = 100;
    let start = Instant::now();
    for _ in 0..iterations {
        let repacked = infer_train::backend::arm::repack::repack_input_q8_k(
            &input_gate,
            n_tokens,
            hidden_size,
        );
        std::hint::black_box(repacked);
    }
    let repack_time_gate =
        start.elapsed().as_micros() as f64 / iterations as f64;

    // Test down_proj input (intermediate_size)
    let nb_down = intermediate_size / 256;
    let input_down: Vec<infer_train::types::BlockQ8_K> =
        vec![unsafe { std::mem::zeroed() }; n_tokens * nb_down];

    // Warmup
    for _ in 0..3 {
        let _ = infer_train::backend::arm::repack::repack_input_q8_k(
            &input_down,
            n_tokens,
            intermediate_size,
        );
    }

    let start = Instant::now();
    for _ in 0..iterations {
        let repacked = infer_train::backend::arm::repack::repack_input_q8_k(
            &input_down,
            n_tokens,
            intermediate_size,
        );
        std::hint::black_box(repacked);
    }
    let repack_time_down =
        start.elapsed().as_micros() as f64 / iterations as f64;

    println!("\nResults:");
    println!(
        "gate/up repack ({} features): {:.2} µs",
        hidden_size, repack_time_gate
    );
    println!(
        "down repack ({} features): {:.2} µs",
        intermediate_size, repack_time_down
    );
    println!(
        "Total repack per layer: {:.2} µs",
        repack_time_gate + repack_time_down
    );
    println!(
        "Total repack 28 layers: {:.2} ms",
        (repack_time_gate + repack_time_down) * 28.0 / 1000.0
    );
}

// Simulated prefill benchmark without model loading
// Compare: single GEMM vs sequential GEMMs
use clap::Parser;
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::gemm::mul_mat_q5_k;
#[cfg(target_arch = "aarch64")]
use infer_train::types::{BlockQ8_K, QK_K};

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "1536")]
    hidden_size: usize,
    #[arg(long, default_value = "8960")]
    intermediate_size: usize,
    #[arg(long, default_value = "512")]
    batch: usize,
    #[arg(long, default_value = "4")]
    n_layers: usize,
    #[arg(long, default_value = "8")]
    threads: usize,
    #[arg(long, default_value = "3")]
    iterations: usize,
}

#[cfg(target_arch = "aarch64")]
fn main() {
    let args = Args::parse();

    let hidden = args.hidden_size;
    let intermediate = args.intermediate_size;
    let batch = args.batch;
    let n_layers = args.n_layers;
    let n_threads = args.threads;
    let iterations = args.iterations;

    println!("=== Simulated Prefill Benchmark ===");
    println!("hidden_size: {}, intermediate_size: {}", hidden, intermediate);
    println!(
        "batch: {}, n_layers: {}, threads: {}",
        batch, n_layers, n_threads
    );

    const Q5_K_BLOCK_SIZE: usize = 176;

    // Create weight buffers (simulate Q5_K quantized weights)
    let gate_proj_blocks = intermediate * (hidden / QK_K);
    let gate_proj_data: Vec<u8> = (0..gate_proj_blocks * Q5_K_BLOCK_SIZE)
        .map(|i| ((i * 7 + 13) % 256) as u8)
        .collect();

    let up_proj_data: Vec<u8> = (0..gate_proj_blocks * Q5_K_BLOCK_SIZE)
        .map(|i| ((i * 11 + 17) % 256) as u8)
        .collect();

    let down_proj_blocks = hidden * (intermediate / QK_K);
    let down_proj_data: Vec<u8> = (0..down_proj_blocks * Q5_K_BLOCK_SIZE)
        .map(|i| ((i * 13 + 19) % 256) as u8)
        .collect();

    // Create input buffer (Q8_K quantized)
    let nb = hidden / QK_K;
    let input: Vec<BlockQ8_K> = (0..batch * nb)
        .map(|i| BlockQ8_K {
            d: 1.0,
            qs: core::array::from_fn(|j| ((i * 17 + j * 3 + 5) % 256) as i8),
            bsums: core::array::from_fn(|j| ((i + j) % 100) as i16),
        })
        .collect();

    // Output buffers
    let mut gate_out = vec![0.0f32; batch * intermediate];
    let mut up_out = vec![0.0f32; batch * intermediate];
    let mut down_out = vec![0.0f32; batch * hidden];

    // Warmup
    for _ in 0..3 {
        let _ = mul_mat_q5_k(
            &gate_proj_data,
            0,
            &input,
            &mut gate_out,
            intermediate,
            hidden,
            batch,
            n_threads,
        );
        let _ = mul_mat_q5_k(
            &up_proj_data,
            0,
            &input,
            &mut up_out,
            intermediate,
            hidden,
            batch,
            n_threads,
        );
        let _ = mul_mat_q5_k(
            &down_proj_data,
            0,
            &input,
            &mut down_out,
            hidden,
            intermediate,
            batch,
            n_threads,
        );
    }

    // Benchmark
    let mut total_us = 0u64;
    for _ in 0..iterations {
        let start = Instant::now();
        for _ in 0..n_layers {
            let _ = mul_mat_q5_k(
                &gate_proj_data,
                0,
                &input,
                &mut gate_out,
                intermediate,
                hidden,
                batch,
                n_threads,
            );
            let _ = mul_mat_q5_k(
                &up_proj_data,
                0,
                &input,
                &mut up_out,
                intermediate,
                hidden,
                batch,
                n_threads,
            );
            let _ = mul_mat_q5_k(
                &down_proj_data,
                0,
                &input,
                &mut down_out,
                hidden,
                intermediate,
                batch,
                n_threads,
            );
        }
        total_us += start.elapsed().as_micros() as u64;
    }
    let avg_ms = total_us as f64 / iterations as f64 / 1000.0;

    // Total FLOPS: 3 GEMM per layer (gate + up + down)
    // gate/up: 2 * intermediate * hidden * batch
    // down: 2 * hidden * intermediate * batch
    let flops_per_layer =
        2.0 * intermediate as f64 * hidden as f64 * batch as f64 * 3.0;
    let total_flops = n_layers as f64 * flops_per_layer;

    println!("\n=== Results ===");
    println!("Total time: {:.2} ms for {} layers", avg_ms, n_layers);
    println!("Per layer: {:.2} ms", avg_ms / n_layers as f64);
    println!("Throughput: {:.2} GFLOPS", total_flops / (avg_ms * 1e6));
    println!(
        "Tokens/sec: {:.2}",
        batch as f64 / avg_ms * 1000.0 * n_layers as f64
    );
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

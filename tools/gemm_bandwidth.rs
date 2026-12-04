// Simple GEMM bandwidth test
use clap::Parser;
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::gemm::mul_mat_q5_k;
#[cfg(target_arch = "aarch64")]
use infer_train::types::{BlockQ5_K, BlockQ8_K, QK_K};

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "8960")]
    rows: usize,
    #[arg(long, default_value = "1536")]
    cols: usize,
    #[arg(long, default_value = "512")]
    batch: usize,
}

#[cfg(target_arch = "aarch64")]
fn main() {
    let args = Args::parse();

    let rows = args.rows;
    let cols = args.cols;
    let batch = args.batch;
    let nb = cols / QK_K;

    // Calculate expected memory access
    let weight_bytes = rows * nb * std::mem::size_of::<BlockQ5_K>();
    let input_bytes = batch * nb * std::mem::size_of::<BlockQ8_K>();
    let output_bytes = batch * rows * std::mem::size_of::<f32>();
    let total_bytes = weight_bytes + input_bytes + output_bytes;

    println!("=== GEMM Bandwidth Analysis ===");
    println!("Shape: {}x{} x {}x{}", rows, cols, cols, batch);
    println!("Weight: {} MB", weight_bytes as f64 / 1e6);
    println!("Input: {} MB", input_bytes as f64 / 1e6);
    println!("Output: {} MB", output_bytes as f64 / 1e6);
    println!("Total data: {} MB", total_bytes as f64 / 1e6);

    // Create test data
    let mut weight_data = vec![0u8; weight_bytes];
    let input: Vec<BlockQ8_K> = vec![unsafe { std::mem::zeroed() }; batch * nb];
    let mut output = vec![0.0f32; batch * rows];

    // Warmup
    for _ in 0..3 {
        mul_mat_q5_k(
            &weight_data,
            0,
            &input,
            &mut output,
            rows,
            cols,
            batch,
            8,
        )
        .unwrap();
    }

    // Benchmark
    let iterations = 10;
    let mut total_time = 0u64;

    for _ in 0..iterations {
        let start = Instant::now();
        mul_mat_q5_k(
            &weight_data,
            0,
            &input,
            &mut output,
            rows,
            cols,
            batch,
            8,
        )
        .unwrap();
        total_time += start.elapsed().as_micros() as u64;
    }

    let avg_ms = total_time as f64 / iterations as f64 / 1000.0;
    let flops = 2.0 * rows as f64 * cols as f64 * batch as f64;
    let gflops = flops / (avg_ms * 1e6);
    let bandwidth_gbps = total_bytes as f64 / (avg_ms * 1e-3) / 1e9;

    println!("\nResults:");
    println!("  Time: {:.2} ms", avg_ms);
    println!("  Compute: {:.1} GFLOPS", gflops);
    println!("  Memory bandwidth: {:.1} GB/s", bandwidth_gbps);

    // MacBook Pro M3 theoretical bandwidth: ~100 GB/s
    println!(
        "\nNote: M3 memory bandwidth ~100 GB/s, achieved {:.0}%",
        bandwidth_gbps / 100.0 * 100.0
    );
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

// Test vec_dot performance
use clap::Parser;
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::vec_dot::{
    vec_dot_q5_k_q8_k, vec_dot_q5_k_q8_k_2rows_1input,
};
#[cfg(target_arch = "aarch64")]
use infer_train::types::{BlockQ5_K, BlockQ8_K, QK_K};

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "48")]
    nb: usize, // number of blocks (in_features / QK_K)
    #[arg(long, default_value = "1000000")]
    iterations: usize,
}

#[cfg(target_arch = "aarch64")]
fn main() {
    let args = Args::parse();
    let nb = args.nb;

    println!("=== vec_dot Performance ===");
    println!("nb = {} blocks (in_features = {})", nb, nb * QK_K);
    println!("iterations = {}", args.iterations);

    // Create test data
    let mut row0: Vec<BlockQ5_K> = Vec::with_capacity(nb);
    let mut row1: Vec<BlockQ5_K> = Vec::with_capacity(nb);
    let mut input: Vec<BlockQ8_K> = Vec::with_capacity(nb);

    for i in 0..nb {
        // Zero-initialized BlockQ5_K
        row0.push(unsafe { std::mem::zeroed() });
        row1.push(unsafe { std::mem::zeroed() });
        input.push(BlockQ8_K {
            d: 1.0,
            qs: core::array::from_fn(|j| ((i + j) % 256) as i8),
            bsums: core::array::from_fn(|j| ((i + j) % 100) as i16),
        });
    }

    // Warmup
    for _ in 0..1000 {
        let _ = unsafe { vec_dot_q5_k_q8_k(&row0, &input) };
        let _ = unsafe { vec_dot_q5_k_q8_k_2rows_1input(&row0, &row1, &input) };
    }

    // Test single row
    let start = Instant::now();
    for _ in 0..args.iterations {
        let _ = unsafe { vec_dot_q5_k_q8_k(&row0, &input) };
    }
    let single_time = start.elapsed();

    // Test 2-rows
    let start = Instant::now();
    for _ in 0..args.iterations {
        let _ = unsafe { vec_dot_q5_k_q8_k_2rows_1input(&row0, &row1, &input) };
    }
    let two_time = start.elapsed();

    let single_ns = single_time.as_nanos() as f64 / args.iterations as f64;
    let two_ns = two_time.as_nanos() as f64 / args.iterations as f64;

    let flops_per_call = 2.0 * (nb * QK_K) as f64;
    let single_gflops = flops_per_call / (single_ns * 1e-9) / 1e9;
    let two_gflops = (2.0 * flops_per_call) / (two_ns * 1e-9) / 1e9;

    println!("\nvec_dot_q5_k_q8_k (single row):");
    println!("  Time: {:.2} ns/call", single_ns);
    println!("  Throughput: {:.2} GFLOPS", single_gflops);

    println!("\nvec_dot_q5_k_q8_k_2rows_1input (2 rows):");
    println!("  Time: {:.2} ns/call", two_ns);
    println!("  Throughput: {:.2} GFLOPS", two_gflops);
    println!("  Per-row time: {:.2} ns/row", two_ns / 2.0);

    println!("\n2-rows speedup: {:.2}x", (2.0 * single_ns) / two_ns);
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

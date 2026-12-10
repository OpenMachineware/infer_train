// Comprehensive GEMM performance test for all quantization formats
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::gemm::{
    mul_mat_q4_0, mul_mat_q4_k, mul_mat_q5_k, mul_mat_q6_k,
};
#[cfg(target_arch = "aarch64")]
use infer_train::types::{
    BlockQ4_K, BlockQ5_K, BlockQ6_K, BlockQ8_0, BlockQ8_K, QK_K,
};

const QK4_0: usize = 32;

#[cfg(target_arch = "aarch64")]
fn create_q8k_input(batch: usize, nb: usize) -> Vec<BlockQ8_K> {
    (0..batch * nb)
        .map(|i| BlockQ8_K {
            d: 1.0,
            qs: core::array::from_fn(|j| ((i * 17 + j * 3 + 5) % 256) as i8),
            bsums: core::array::from_fn(|j| ((i + j) % 100) as i16),
        })
        .collect()
}

#[cfg(target_arch = "aarch64")]
fn create_q80_input(batch: usize, nb: usize) -> Vec<BlockQ8_0> {
    (0..batch * nb)
        .map(|i| BlockQ8_0 {
            d: half::f16::from_f32(1.0f32).to_bits(),
            qs: core::array::from_fn(|j| ((i * 17 + j * 3 + 5) % 256) as i8),
        })
        .collect()
}

#[cfg(target_arch = "aarch64")]
fn benchmark_gemm(
    name: &str,
    weight_data: &[u8],
    input: &[BlockQ8_K],
    output: &mut [f32],
    rows: usize,
    cols: usize,
    batch: usize,
    n_threads: usize,
    gemm_fn: fn(
        &[u8],
        usize,
        &[BlockQ8_K],
        &mut [f32],
        usize,
        usize,
        usize,
        usize,
    ) -> Result<(), String>,
) -> f64 {
    let iterations = 5;

    // Warmup
    for _ in 0..2 {
        let _ = gemm_fn(
            weight_data,
            0,
            input,
            output,
            rows,
            cols,
            batch,
            n_threads,
        );
    }

    let mut total_ns = 0u64;
    for _ in 0..iterations {
        let start = Instant::now();
        let _ = gemm_fn(
            weight_data,
            0,
            input,
            output,
            rows,
            cols,
            batch,
            n_threads,
        );
        total_ns += start.elapsed().as_nanos() as u64;
    }

    let avg_ms = total_ns as f64 / iterations as f64 / 1_000_000.0;
    let gflops =
        (2.0 * rows as f64 * cols as f64 * batch as f64) / (avg_ms * 1e6);

    println!("{:<15} {:8.2} ms  {:7.1} GFLOPS", name, avg_ms, gflops);
    gflops
}

#[cfg(target_arch = "aarch64")]
fn benchmark_gemm_q4_0(
    name: &str,
    weight_data: &[u8],
    input: &[BlockQ8_0],
    output: &mut [f32],
    rows: usize,
    cols: usize,
    batch: usize,
    n_threads: usize,
) -> f64 {
    let iterations = 5;

    // Warmup
    for _ in 0..2 {
        let _ = mul_mat_q4_0(
            weight_data,
            0,
            input,
            output,
            rows,
            cols,
            batch,
            n_threads,
        );
    }

    let mut total_ns = 0u64;
    for _ in 0..iterations {
        let start = Instant::now();
        let _ = mul_mat_q4_0(
            weight_data,
            0,
            input,
            output,
            rows,
            cols,
            batch,
            n_threads,
        );
        total_ns += start.elapsed().as_nanos() as u64;
    }

    let avg_ms = total_ns as f64 / iterations as f64 / 1_000_000.0;
    let gflops =
        (2.0 * rows as f64 * cols as f64 * batch as f64) / (avg_ms * 1e6);

    println!("{:<15} {:8.2} ms  {:7.1} GFLOPS", name, avg_ms, gflops);
    gflops
}

#[cfg(target_arch = "aarch64")]
fn main() {
    let n_threads = 8;

    // Prefill scenario: 8960x1536 x 1536x512 (typical FFN layer)
    let rows = 8960;
    let cols = 1536;
    let batch = 512;
    let nb = cols / QK_K;
    let nb_0 = cols / QK4_0;

    println!("=== GEMM Performance Test ===");
    println!("Shape: {}x{} x {}x{}", rows, cols, cols, batch);
    println!("Threads: {}", n_threads);
    println!();

    let input = create_q8k_input(batch, nb);
    let input_0 = create_q80_input(batch, nb_0);
    let mut output = vec![0.0f32; batch * rows];

    // Q5_K weights
    const Q5_K_BLOCK_SIZE: usize = 176;
    let q5k_weight: Vec<u8> = (0..rows * nb * Q5_K_BLOCK_SIZE)
        .map(|i| ((i * 7 + 13) % 256) as u8)
        .collect();

    // Q4_K weights
    const Q4_K_BLOCK_SIZE: usize = 144;
    let q4k_weight: Vec<u8> = (0..rows * nb * Q4_K_BLOCK_SIZE)
        .map(|i| ((i * 11 + 17) % 256) as u8)
        .collect();

    // Q6_K weights
    const Q6_K_BLOCK_SIZE: usize = 210;
    let q6k_weight: Vec<u8> = (0..rows * nb * Q6_K_BLOCK_SIZE)
        .map(|i| ((i * 13 + 19) % 256) as u8)
        .collect();

    // Q4_0 weights (18 bytes per block)
    const Q4_0_BLOCK_SIZE: usize = 18;
    let q40_weight: Vec<u8> = (0..rows * nb_0 * Q4_0_BLOCK_SIZE)
        .map(|i| ((i * 11 + 17) % 256) as u8)
        .collect();

    println!("Format          Time        Throughput");
    println!("----------------------------------------");

    let mut output1 = output.clone();
    let mut output2 = output.clone();
    let mut output3 = output.clone();
    let mut output4 = output.clone();

    let gflops_q5 = benchmark_gemm(
        "Q5_K",
        &q5k_weight,
        &input,
        &mut output1,
        rows,
        cols,
        batch,
        n_threads,
        mul_mat_q5_k,
    );

    let gflops_q4 = benchmark_gemm(
        "Q4_K",
        &q4k_weight,
        &input,
        &mut output2,
        rows,
        cols,
        batch,
        n_threads,
        mul_mat_q4_k,
    );

    let gflops_q6 = benchmark_gemm(
        "Q6_K",
        &q6k_weight,
        &input,
        &mut output3,
        rows,
        cols,
        batch,
        n_threads,
        mul_mat_q6_k,
    );

    let gflops_q40 = benchmark_gemm_q4_0(
        "Q4_0",
        &q40_weight,
        &input_0,
        &mut output4,
        rows,
        cols,
        batch,
        n_threads,
    );

    println!();
    println!("Summary:");
    println!("  Q5_K: {:.1} GFLOPS", gflops_q5);
    println!("  Q4_K: {:.1} GFLOPS", gflops_q4);
    println!("  Q6_K: {:.1} GFLOPS", gflops_q6);
    println!("  Q4_0: {:.1} GFLOPS", gflops_q40);
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

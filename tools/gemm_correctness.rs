// Verify GEMM correctness
use clap::Parser;
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::gemm::{
    mul_mat_q5_k, mul_mat_q5_k_parallel_safe,
};
#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::gemm_tiled::{TiledWorkspace, gemm_q5k_tiled};
#[cfg(target_arch = "aarch64")]
use infer_train::types::{BlockQ8_K, QK_K, QuantType};

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "256")]
    rows: usize,
    #[arg(long, default_value = "256")]
    cols: usize,
    #[arg(long, default_value = "128")]
    batch: usize,
}

#[cfg(target_arch = "aarch64")]
fn main() {
    let args = Args::parse();

    let rows = args.rows;
    let cols = args.cols;
    let batch = args.batch;
    let n_threads = 4;
    let nb = cols / QK_K;

    println!("=== GEMM Correctness Check ===");
    println!("Shape: {}x{} x {}x{}", rows, cols, cols, batch);

    // Create test weights (Q5_K) with a simple pattern
    const Q5_K_BLOCK_SIZE: usize = 176;
    let weight_size = rows * nb * Q5_K_BLOCK_SIZE;
    let mut weight_data = vec![0u8; weight_size];
    // Initialize with a pattern that makes verification easier
    for (i, b) in weight_data.iter_mut().enumerate() {
        *b = ((i % 256) as u8);
    }

    // Create test input (Q8_K)
    let input_size = batch * nb;
    let input: Vec<BlockQ8_K> = (0..input_size)
        .map(|i| BlockQ8_K {
            d: 1.0,
            qs: core::array::from_fn(|j| ((i + j) % 256) as i8),
            bsums: core::array::from_fn(|j| ((i + j) % 100) as i16),
        })
        .collect();

    // Create output buffers
    let mut output1 = vec![0.0f32; batch * rows];
    let mut output2 = vec![0.0f32; batch * rows];
    let mut output3 = vec![0.0f32; batch * rows];

    // Run all versions
    println!("\nRunning standard GEMM...");
    let start = Instant::now();
    mul_mat_q5_k(
        &weight_data,
        0,
        &input,
        &mut output1,
        rows,
        cols,
        batch,
        n_threads,
    )
    .unwrap();
    println!("  Time: {:?}", start.elapsed());

    println!("\nRunning parallel_safe GEMM...");
    let start = Instant::now();
    mul_mat_q5_k_parallel_safe(
        &weight_data,
        0,
        &input,
        &mut output2,
        rows,
        cols,
        batch,
        n_threads,
    )
    .unwrap();
    println!("  Time: {:?}", start.elapsed());

    println!("\nRunning tiled GEMM...");
    let start = Instant::now();
    unsafe {
        let mut workspace = TiledWorkspace::new();
        gemm_q5k_tiled(
            &weight_data,
            0,
            &input,
            &mut output3,
            rows,
            cols,
            batch,
            &mut workspace,
        );
    }
    println!("  Time: {:?}", start.elapsed());

    // Compare results
    println!("\n=== Comparing standard vs parallel_safe ===");
    let mut max_diff = 0.0f32;
    let mut diff_count = 0;
    for i in 0..output1.len() {
        let diff = (output1[i] - output2[i]).abs();
        if diff > max_diff {
            max_diff = diff;
        }
        if diff > 0.001 {
            diff_count += 1;
        }
    }
    println!("Max diff: {}", max_diff);
    println!("Diff count: {}", diff_count);
    if max_diff < 0.001 {
        println!("✓ Match!");
    } else {
        println!("✗ Differ!");
    }

    println!("\n=== Comparing standard vs tiled ===");
    let mut max_diff = 0.0f32;
    let mut diff_count = 0;
    for i in 0..output1.len() {
        let diff = (output1[i] - output3[i]).abs();
        if diff > max_diff {
            max_diff = diff;
        }
        if diff > 0.001 {
            diff_count += 1;
            if diff_count <= 5 {
                println!(
                    "Diff at [{}]: {} vs {} (diff={})",
                    i, output1[i], output3[i], diff
                );
            }
        }
    }
    println!("Max diff: {}", max_diff);
    println!("Diff count: {}", diff_count);
    if max_diff < 0.001 {
        println!("✓ Match!");
    } else {
        println!("✗ Differ!");
    }

    // Check how many non-zero values we have
    let non_zero1 = output1.iter().filter(|&&x| x != 0.0).count();
    let non_zero2 = output2.iter().filter(|&&x| x != 0.0).count();
    let non_zero3 = output3.iter().filter(|&&x| x != 0.0).count();
    println!(
        "\nNon-zero values: standard={}, parallel_safe={}, tiled={}",
        non_zero1, non_zero2, non_zero3
    );
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

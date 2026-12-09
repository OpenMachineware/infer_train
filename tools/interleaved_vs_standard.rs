// Compare interleaved GEMM vs standard GEMM performance
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::gemm::mul_mat_q5_k;
#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::interleaved_gemm::gemm_q5_k_x8_q8_k_x4;
#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::repack::{
    repack_input_q8_k, repack_weight_q5_k,
};
#[cfg(target_arch = "aarch64")]
use infer_train::types::{BlockQ5_K, BlockQ8_K, QK_K};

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
fn create_q5k_weights(rows: usize, nb: usize) -> Vec<BlockQ5_K> {
    (0..rows * nb)
        .map(|i| BlockQ5_K {
            d: 0x4000,    // 1.0 in half-precision (approx)
            dmin: 0x3400, // 0.5 in half-precision (approx)
            scales: core::array::from_fn(|j| ((i * 7 + j * 11 + 3) % 64) as u8),
            qh: core::array::from_fn(|j| ((i * 13 + j * 7 + 5) % 256) as u8),
            qs: core::array::from_fn(|j| ((i * 17 + j * 3 + 7) % 256) as u8),
        })
        .collect()
}

#[cfg(target_arch = "aarch64")]
fn main() {
    let rows = 8960; // typical gate_proj/up_proj output
    let cols = 1536; // hidden_size
    let batch = 512;
    let n_threads = 8;
    let nb = cols / QK_K;

    println!("=== Interleaved vs Standard GEMM ===");
    println!("Shape: {}x{} x {}x{}", rows, cols, cols, batch);
    println!("Threads: {}", n_threads);
    println!();

    // Create input and weights
    let input = create_q8k_input(batch, nb);
    let weights = create_q5k_weights(rows, nb);

    // Convert weights to raw bytes for standard GEMM
    let weight_bytes: Vec<u8> = unsafe {
        std::slice::from_raw_parts(
            weights.as_ptr() as *const u8,
            weights.len() * std::mem::size_of::<BlockQ5_K>(),
        )
        .to_vec()
    };

    // Repack for interleaved GEMM
    println!("Repacking input and weights for interleaved GEMM...");
    let input_interleaved = repack_input_q8_k(&input, batch, cols);
    let weights_interleaved = repack_weight_q5_k(&weights, rows, cols);
    println!("Done.\n");

    let iterations = 10;

    // Method 1: Standard GEMM
    println!("Method 1: Standard mul_mat_q5_k");
    let mut output1 = vec![0.0f32; batch * rows];

    // Warmup
    for _ in 0..3 {
        let _ = mul_mat_q5_k(
            &weight_bytes,
            0,
            &input,
            &mut output1,
            rows,
            cols,
            batch,
            n_threads,
        );
    }

    let mut total_ns = 0u64;
    for _ in 0..iterations {
        let start = Instant::now();
        let _ = mul_mat_q5_k(
            &weight_bytes,
            0,
            &input,
            &mut output1,
            rows,
            cols,
            batch,
            n_threads,
        );
        total_ns += start.elapsed().as_nanos() as u64;
    }
    let avg1 = total_ns as f64 / iterations as f64 / 1_000_000.0;
    println!("  Avg time: {:.2} ms", avg1);

    // Method 2: Interleaved GEMM
    println!("\nMethod 2: Interleaved gemm_q5_k_x8_q8_k_x4");
    let mut output2 = vec![0.0f32; batch * rows];

    // Warmup
    for _ in 0..3 {
        unsafe {
            gemm_q5_k_x8_q8_k_x4(
                &weights_interleaved,
                &input_interleaved,
                &mut output2,
                rows,
                cols,
                batch,
                n_threads,
            );
        }
    }

    let mut total_ns = 0u64;
    for _ in 0..iterations {
        let start = Instant::now();
        unsafe {
            gemm_q5_k_x8_q8_k_x4(
                &weights_interleaved,
                &input_interleaved,
                &mut output2,
                rows,
                cols,
                batch,
                n_threads,
            );
        }
        total_ns += start.elapsed().as_nanos() as u64;
    }
    let avg2 = total_ns as f64 / iterations as f64 / 1_000_000.0;
    println!("  Avg time: {:.2} ms", avg2);

    // Compare results
    println!("\n=== Results Comparison ===");
    let mut max_diff = 0.0f32;
    let mut sum_diff = 0.0f32;
    let mut count = 0;
    for (a, b) in output1.iter().zip(output2.iter()) {
        let diff = (a - b).abs();
        max_diff = max_diff.max(diff);
        sum_diff += diff;
        count += 1;
    }
    println!("Max difference: {:.6}", max_diff);
    println!("Avg difference: {:.6}", sum_diff / count as f32);

    // Summary
    println!("\n=== Summary ===");
    println!("Standard:    {:.2} ms", avg1);
    println!(
        "Interleaved: {:.2} ms ({:+.1}%)",
        avg2,
        (avg2 - avg1) / avg1 * 100.0
    );

    // Throughput in GFLOPS
    let flops = 2.0 * rows as f64 * cols as f64 * batch as f64;
    println!("\nStandard:    {:.1} GFLOPS", flops / avg1 / 1e6);
    println!("Interleaved: {:.1} GFLOPS", flops / avg2 / 1e6);
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This tool requires aarch64");
}

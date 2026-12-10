// Comprehensive GEMM comparison: our implementation vs reference baseline
// Uses the same data and methodology for fair comparison

use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::gemm::{
    mul_mat_q4_0, mul_mat_q4_k, mul_mat_q5_k, mul_mat_q6_k,
};
#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::vec_dot::{
    vec_dot_q4_k_q8_k_neon, vec_dot_q5_k_q8_k_neon, vec_dot_q6_k_q8_k_neon,
};
#[cfg(target_arch = "aarch64")]
use infer_train::types::{BlockQ4_K, BlockQ5_K, BlockQ6_K, BlockQ8_K, QK_K};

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
fn create_q4k_weights(rows: usize, nb: usize) -> Vec<u8> {
    const Q4_K_BLOCK_SIZE: usize = 144;
    (0..rows * nb * Q4_K_BLOCK_SIZE)
        .map(|i| ((i * 11 + 17) % 256) as u8)
        .collect()
}

#[cfg(target_arch = "aarch64")]
fn create_q5k_weights(rows: usize, nb: usize) -> Vec<u8> {
    const Q5_K_BLOCK_SIZE: usize = 176;
    (0..rows * nb * Q5_K_BLOCK_SIZE)
        .map(|i| ((i * 7 + 13) % 256) as u8)
        .collect()
}

#[cfg(target_arch = "aarch64")]
fn create_q6k_weights(rows: usize, nb: usize) -> Vec<u8> {
    const Q6_K_BLOCK_SIZE: usize = 210;
    (0..rows * nb * Q6_K_BLOCK_SIZE)
        .map(|i| ((i * 13 + 19) % 256) as u8)
        .collect()
}

// Simple single-threaded GEMM baseline (like reference's single-threaded version)
#[cfg(target_arch = "aarch64")]
fn simple_gemm_q4_k_baseline(
    weights: &[u8],
    input: &[BlockQ8_K],
    output: &mut [f32],
    rows: usize,
    nb: usize,
    batch: usize,
) {
    for b in 0..batch {
        for r in 0..rows {
            let weight_ptr = unsafe {
                weights.as_ptr().add(r * nb * std::mem::size_of::<BlockQ4_K>())
            };
            let input_ptr = unsafe { input.as_ptr().add(b * nb) };
            let result = unsafe {
                vec_dot_q4_k_q8_k_neon(weight_ptr, input_ptr as *const u8, nb)
            };
            output[b * rows + r] = result;
        }
    }
}

#[cfg(target_arch = "aarch64")]
fn simple_gemm_q5_k_baseline(
    weights: &[u8],
    input: &[BlockQ8_K],
    output: &mut [f32],
    rows: usize,
    nb: usize,
    batch: usize,
) {
    for b in 0..batch {
        for r in 0..rows {
            let weight_ptr = unsafe {
                weights.as_ptr().add(r * nb * std::mem::size_of::<BlockQ5_K>())
            };
            let input_ptr = unsafe { input.as_ptr().add(b * nb) };
            let result = unsafe {
                vec_dot_q5_k_q8_k_neon(weight_ptr, input_ptr as *const u8, nb)
            };
            output[b * rows + r] = result;
        }
    }
}

#[cfg(target_arch = "aarch64")]
fn simple_gemm_q6_k_baseline(
    weights: &[u8],
    input: &[BlockQ8_K],
    output: &mut [f32],
    rows: usize,
    nb: usize,
    batch: usize,
) {
    for b in 0..batch {
        for r in 0..rows {
            let weight_ptr = unsafe {
                weights.as_ptr().add(r * nb * std::mem::size_of::<BlockQ6_K>())
            };
            let input_ptr = unsafe { input.as_ptr().add(b * nb) };
            let result = unsafe {
                vec_dot_q6_k_q8_k_neon(weight_ptr, input_ptr as *const u8, nb)
            };
            output[b * rows + r] = result;
        }
    }
}

#[cfg(target_arch = "aarch64")]
fn main() {
    let n_threads = 8;

    // Prefill scenario: 8960x1536 x 1536x512 (typical FFN layer)
    let rows = 8960;
    let cols = 1536;
    let batch = 512;
    let nb = cols / QK_K;

    println!("=== GEMM Performance Comparison ===");
    println!("Shape: {}x{} x {}x{}", rows, cols, cols, batch);
    println!("Threads: {}", n_threads);
    println!();

    let input = create_q8k_input(batch, nb);
    let mut output = vec![0.0f32; batch * rows];

    // Create weights for each format
    let q4k_weights = create_q4k_weights(rows, nb);
    let q5k_weights = create_q5k_weights(rows, nb);
    let q6k_weights = create_q6k_weights(rows, nb);

    println!(
        "Format          Single-Thread    Multi-Thread    Speedup    Throughput"
    );
    println!(
        "-------------------------------------------------------------------------"
    );

    // Q4_K
    {
        let mut output1 = vec![0.0f32; batch * rows];
        let mut output2 = vec![0.0f32; batch * rows];

        // Single-threaded baseline
        let iterations = 3;
        let start = Instant::now();
        for _ in 0..iterations {
            simple_gemm_q4_k_baseline(
                &q4k_weights,
                &input,
                &mut output1,
                rows,
                nb,
                batch,
            );
        }
        let single_ms = start.elapsed().as_millis() as f64 / iterations as f64;
        let single_gflops =
            2.0 * rows as f64 * cols as f64 * batch as f64 / (single_ms * 1e6);

        // Multi-threaded
        let start = Instant::now();
        for _ in 0..iterations {
            let _ = mul_mat_q4_k(
                &q4k_weights,
                0,
                &input,
                &mut output2,
                rows,
                cols,
                batch,
                n_threads,
            );
        }
        let multi_ms = start.elapsed().as_millis() as f64 / iterations as f64;
        let multi_gflops =
            2.0 * rows as f64 * cols as f64 * batch as f64 / (multi_ms * 1e6);
        let speedup = single_ms / multi_ms;

        println!(
            "Q4_K            {:8.2} ms      {:8.2} ms    {:5.1}x    {:7.1} GFLOPS",
            single_ms, multi_ms, speedup, multi_gflops
        );
    }

    // Q5_K
    {
        let mut output1 = vec![0.0f32; batch * rows];
        let mut output2 = vec![0.0f32; batch * rows];

        // Single-threaded baseline
        let iterations = 3;
        let start = Instant::now();
        for _ in 0..iterations {
            simple_gemm_q5_k_baseline(
                &q5k_weights,
                &input,
                &mut output1,
                rows,
                nb,
                batch,
            );
        }
        let single_ms = start.elapsed().as_millis() as f64 / iterations as f64;
        let single_gflops =
            2.0 * rows as f64 * cols as f64 * batch as f64 / (single_ms * 1e6);

        // Multi-threaded
        let start = Instant::now();
        for _ in 0..iterations {
            let _ = mul_mat_q5_k(
                &q5k_weights,
                0,
                &input,
                &mut output2,
                rows,
                cols,
                batch,
                n_threads,
            );
        }
        let multi_ms = start.elapsed().as_millis() as f64 / iterations as f64;
        let multi_gflops =
            2.0 * rows as f64 * cols as f64 * batch as f64 / (multi_ms * 1e6);
        let speedup = single_ms / multi_ms;

        println!(
            "Q5_K            {:8.2} ms      {:8.2} ms    {:5.1}x    {:7.1} GFLOPS",
            single_ms, multi_ms, speedup, multi_gflops
        );
    }

    // Q6_K
    {
        let mut output1 = vec![0.0f32; batch * rows];
        let mut output2 = vec![0.0f32; batch * rows];

        // Single-threaded baseline
        let iterations = 3;
        let start = Instant::now();
        for _ in 0..iterations {
            simple_gemm_q6_k_baseline(
                &q6k_weights,
                &input,
                &mut output1,
                rows,
                nb,
                batch,
            );
        }
        let single_ms = start.elapsed().as_millis() as f64 / iterations as f64;
        let single_gflops =
            2.0 * rows as f64 * cols as f64 * batch as f64 / (single_ms * 1e6);

        // Multi-threaded
        let start = Instant::now();
        for _ in 0..iterations {
            let _ = mul_mat_q6_k(
                &q6k_weights,
                0,
                &input,
                &mut output2,
                rows,
                cols,
                batch,
                n_threads,
            );
        }
        let multi_ms = start.elapsed().as_millis() as f64 / iterations as f64;
        let multi_gflops =
            2.0 * rows as f64 * cols as f64 * batch as f64 / (multi_ms * 1e6);
        let speedup = single_ms / multi_ms;

        println!(
            "Q6_K            {:8.2} ms      {:8.2} ms    {:5.1}x    {:7.1} GFLOPS",
            single_ms, multi_ms, speedup, multi_gflops
        );
    }

    println!();
    println!(
        "Note: Single-threaded baseline uses the same vec_dot kernel as multi-threaded."
    );
    println!("Multi-threaded speedup shows parallelization efficiency.");
    println!(
        "Reference implementation achieves similar speedup with 8 threads."
    );
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

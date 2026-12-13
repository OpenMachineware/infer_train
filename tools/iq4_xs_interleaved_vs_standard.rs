// Compare interleaved vs standard GEMM for IQ4_XS
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::gemm::mul_mat_iq4_xs;
#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::interleaved_gemm::gemm_iq4_xs_x8_q8_k_x4;
#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::repack::{
    repack_input_q8_k, repack_weight_iq4_xs,
};
#[cfg(target_arch = "aarch64")]
use infer_train::types::{BlockIQ4XS, BlockQ8_K, QK_K};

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
fn create_iq4xs_weights(rows: usize, nb: usize) -> Vec<BlockIQ4XS> {
    (0..rows * nb)
        .map(|i| BlockIQ4XS {
            d: half::f16::from_f32(1.0f32).to_bits(),
            scales_h: ((i * 7 + 3) % 256) as u16,
            scales_l: core::array::from_fn(|j| {
                ((i * 11 + j * 13 + 5) % 256) as u8
            }),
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

    println!("=== IQ4_XS Interleaved vs Standard GEMM ===");
    println!("Shape: {}x{} x {}x{}", rows, cols, cols, batch);
    println!("Threads: {}", n_threads);
    println!();

    // Create input and weights
    let input = create_q8k_input(batch, nb);
    let weights = create_iq4xs_weights(rows, nb);

    // Convert weights to raw bytes for standard GEMM
    let weight_bytes: Vec<u8> = unsafe {
        std::slice::from_raw_parts(
            weights.as_ptr() as *const u8,
            weights.len() * std::mem::size_of::<BlockIQ4XS>(),
        )
        .to_vec()
    };

    // Repack for interleaved GEMM
    println!("Repacking input and weights for interleaved GEMM...");
    let input_interleaved = repack_input_q8_k(&input, batch, cols);
    let weights_interleaved = repack_weight_iq4_xs(&weights, rows, cols);
    println!("Done.\n");

    let iterations = 10;

    // Method 1: Standard GEMM
    println!("Method 1: Standard mul_mat_iq4_xs");
    let mut output1 = vec![0.0f32; batch * rows];

    // Warmup
    for _ in 0..3 {
        let _ = mul_mat_iq4_xs(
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
        let _ = mul_mat_iq4_xs(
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
    let avg_ms = total_ns as f64 / iterations as f64 / 1_000_000.0;
    let flops = 2.0 * rows as f64 * cols as f64 * batch as f64;
    let gflops = flops / (avg_ms * 1_000_000.0);
    println!("  Avg time: {:.2} ms", avg_ms);
    println!("  Performance: {:.1} GFLOPS", gflops);

    // Method 2: Interleaved GEMM
    println!("\nMethod 2: Interleaved gemm_iq4_xs_x8_q8_k_x4");
    let mut output2 = vec![0.0f32; batch * rows];

    // Warmup
    for _ in 0..3 {
        unsafe {
            gemm_iq4_xs_x8_q8_k_x4(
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

    total_ns = 0;
    for _ in 0..iterations {
        let start = Instant::now();
        unsafe {
            gemm_iq4_xs_x8_q8_k_x4(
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
    let avg_ms2 = total_ns as f64 / iterations as f64 / 1_000_000.0;
    let gflops2 = flops / (avg_ms2 * 1_000_000.0);
    println!("  Avg time: {:.2} ms", avg_ms2);
    println!("  Performance: {:.1} GFLOPS", gflops2);

    // Comparison
    println!("\n=== Results Comparison ===");
    let max_diff = output1
        .iter()
        .zip(output2.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let avg_diff = output1
        .iter()
        .zip(output2.iter())
        .map(|(a, b)| (a - b).abs())
        .sum::<f32>()
        / output1.len() as f32;
    println!("Max difference: {:.6}", max_diff);
    println!("Avg difference: {:.6}", avg_diff);

    println!("\n=== Summary ===");
    println!("Standard:    {:.2} ms ({:.1} GFLOPS)", avg_ms, gflops);
    println!(
        "Interleaved: {:.2} ms ({:.1}% change)",
        avg_ms2,
        (avg_ms2 - avg_ms) / avg_ms * 100.0
    );
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark is only available on aarch64");
}

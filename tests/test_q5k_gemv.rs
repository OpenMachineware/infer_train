// Test Q5_K interleaved GEMV correctness
// Compare interleaved GEMV against sequential vec_dot

use infer_train::backend::arm::interleaved_gemm::gemv_q5_k_x8_q8_k;
use infer_train::backend::arm::repack::{
    repack_q5_k_to_x8, repack_weight_q5_k,
};
use infer_train::backend::arm::vec_dot::vec_dot_q5_k_q8_k;
use infer_train::types::{BlockQ5_K, BlockQ8_K, QK_K};
use std::f32::consts::PI;

fn fill_q5_k_random(block: &mut BlockQ5_K, seed: u32) {
    // Use simple PRNG for reproducibility
    let mut rng = seed;
    let next = |rng: &mut u32| {
        *rng = rng.wrapping_mul(1103515245).wrapping_add(12345);
        (*rng >> 16) as u8
    };

    // Set scale and min scale (as f16)
    block.d =
        half::f16::to_bits(half::f16::from_f32(0.5 + (seed % 10) as f32 * 0.1));
    block.dmin = half::f16::to_bits(half::f16::from_f32(0.01));

    // Fill scales (12 bytes encode 16 scales and 16 mins, 6 bits each)
    // For simplicity, set all scales to 32 (mid-range)
    for i in 0..12 {
        block.scales[i] = next(&mut rng) % 64;
    }

    // Fill qs (128 bytes, each byte has two 4-bit values)
    for i in 0..128 {
        block.qs[i] = next(&mut rng);
    }

    // Fill qh (32 bytes, each byte has 8 high bits for 8 elements)
    for i in 0..32 {
        block.qh[i] = next(&mut rng);
    }
}

fn fill_q8_k_random(block: &mut BlockQ8_K, seed: u32) {
    let mut rng = seed;
    let next = |rng: &mut u32| {
        *rng = rng.wrapping_mul(1103515245).wrapping_add(12345);
        ((*rng >> 16) as i8) % 64 // Range -64 to 63
    };

    block.d = 0.3 + (seed % 5) as f32 * 0.1;

    // Fill qs (256 bytes)
    for i in 0..256 {
        block.qs[i] = next(&mut rng);
    }

    // Compute bsums (sum of absolute values in groups of 16)
    for g in 0..16 {
        let mut sum: i16 = 0;
        for i in 0..16 {
            sum += block.qs[g * 16 + i].abs() as i16;
        }
        block.bsums[g] = sum;
    }
}

fn main() {
    println!("=== Q5_K Interleaved GEMV Correctness Test ===\n");

    // Test dimensions
    let in_features = 256; // 1 block
    let out_features = 16; // 2 rows of 8 columns

    let nb = in_features / QK_K; // 1 block
    let n_rows = out_features / 8; // 2 groups of 8 columns

    // Create weight matrix (out_features rows, in_features columns)
    let mut weights: Vec<BlockQ5_K> = Vec::new();
    for row in 0..out_features {
        let mut block = unsafe { std::mem::zeroed() };
        fill_q5_k_random(&mut block, (row * 1000 + 42) as u32);
        weights.push(block);
    }

    // Create input vector
    let mut input: Vec<BlockQ8_K> = Vec::new();
    for b in 0..nb {
        let mut block = unsafe { std::mem::zeroed() };
        fill_q8_k_random(&mut block, (b * 1000 + 123) as u32);
        input.push(block);
    }

    // Compute expected results using sequential vec_dot
    let mut expected: Vec<f32> = vec![0.0; out_features];
    for row in 0..out_features {
        let row_weights: Vec<BlockQ5_K> = vec![weights[row]];
        expected[row] = unsafe { vec_dot_q5_k_q8_k(&row_weights, &input) };
    }

    println!("Expected (sequential vec_dot):");
    for row in 0..out_features {
        println!("  Row {}: {:.6}", row, expected[row]);
    }

    // Repack weights to interleaved format
    let interleaved_weights =
        repack_weight_q5_k(&weights, out_features, in_features);
    println!("\nInterleaved weight blocks: {}", interleaved_weights.len());

    // Compute results using interleaved GEMV
    let mut result: Vec<f32> = vec![0.0; out_features];
    unsafe {
        gemv_q5_k_x8_q8_k(
            &interleaved_weights,
            &input,
            &mut result,
            out_features,
            in_features,
        );
    }

    println!("\nActual (interleaved GEMV):");
    for row in 0..out_features {
        println!("  Row {}: {:.6}", row, result[row]);
    }

    // Compare results
    println!("\n=== Comparison ===");
    let mut max_diff = 0.0f32;
    let mut max_rel_diff = 0.0f32;

    for row in 0..out_features {
        let diff = (expected[row] - result[row]).abs();
        let rel_diff = if expected[row].abs() > 1e-6 {
            diff / expected[row].abs()
        } else {
            diff
        };
        max_diff = max_diff.max(diff);
        max_rel_diff = max_rel_diff.max(rel_diff);
        println!(
            "Row {}: expected={:.6}, actual={:.6}, diff={:.6}, rel_diff={:.4}%",
            row,
            expected[row],
            result[row],
            diff,
            rel_diff * 100.0
        );
    }

    println!("\nMax absolute diff: {:.6}", max_diff);
    println!("Max relative diff: {:.4}%", max_rel_diff * 100.0);

    if max_rel_diff < 0.01 {
        println!("\n✓ Test PASSED: Results match within 1% tolerance");
    } else {
        println!("\n✗ Test FAILED: Results differ significantly");
        std::process::exit(1);
    }
}

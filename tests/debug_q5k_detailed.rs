// Detailed debug test for Q5_K vec_dot
use infer_train::types::{BlockQ5_K, BlockQ8_K, QK_K};
use std::arch::aarch64::*;

fn main() {
    println!("=== Detailed Q5_K vec_dot Debug ===\n");

    // Create simple test data with known values
    let mut q5_block: BlockQ5_K = unsafe { std::mem::zeroed() };
    let mut q8_block: BlockQ8_K = unsafe { std::mem::zeroed() };

    // Set simple scale values
    q5_block.d = half::f16::to_bits(half::f16::from_f32(1.0));
    q5_block.dmin = half::f16::to_bits(half::f16::from_f32(0.1));

    // Set scales to 1-8, mins to 1-8
    let scales: [u8; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
    let mins: [u8; 8] = [1, 2, 3, 4, 5, 6, 7, 8];

    // Encode scales
    for j in 0..4 {
        q5_block.scales[j] = scales[j] & 0x3F;
        q5_block.scales[j + 4] = mins[j] & 0x3F;
    }
    for j in 4..8 {
        q5_block.scales[j - 4] |= (scales[j] >> 4) << 6;
        q5_block.scales[j] |= (mins[j] >> 4) << 6;
        q5_block.scales[j + 4] = (scales[j] & 0x0F) | ((mins[j] & 0x0F) << 4);
    }

    // Set qs and qh to known pattern: all values = 10
    for i in 0..128 {
        q5_block.qs[i] = 0xAA; // Each nibble = 10
    }
    for i in 0..32 {
        q5_block.qh[i] = 0; // No high bits, so all q5 values = 10
    }

    // Set Q8 values to 1
    q8_block.d = 1.0;
    for i in 0..256 {
        q8_block.qs[i] = 1;
    }
    // Calculate bsums
    for g in 0..16 {
        let mut sum: i16 = 0;
        for i in 0..16 {
            sum += q8_block.qs[g * 16 + i] as i16;
        }
        q8_block.bsums[g] = sum;
    }

    println!("Q5_K block:");
    println!("  d = 1.0, dmin = 0.1");
    println!("  scales = {:?}", scales);
    println!("  mins = {:?}", mins);
    println!("  qs (first 8 bytes) = {:?}", &q5_block.qs[0..8]);
    println!("  qh (first 8 bytes) = {:?}", &q5_block.qh[0..8]);

    println!("\nQ8_K block:");
    println!("  d = 1.0");
    println!("  qs (first 16) = {:?}", &q8_block.qs[0..16]);
    println!("  bsums = {:?}", q8_block.bsums);

    // Compute expected result
    println!("\n=== Expected Calculation ===");

    // Each q5 value = 10 (low nibble only, no high bit)
    // Each q8 value = 1
    // dot product for each element = 10 * 1 = 10
    // Total for 256 elements = 2560

    // But scales are applied per subblock
    // Subblock 0 (elements 0-31): scale = 1, so contribution = 10 * 1 * 32 = 320
    // Subblock 1 (elements 32-63): scale = 2, so contribution = 10 * 2 * 32 = 640
    // ...etc

    let mut expected_sum = 0i32;
    for sb in 0..8 {
        let contribution = 10 * scales[sb] as i32 * 32; // 32 elements per subblock
        expected_sum += contribution;
        println!(
            "  Subblock {}: scale={}, contribution={}",
            sb, scales[sb], contribution
        );
    }
    println!("  Total scale contribution = {}", expected_sum);

    // Min correction
    let mut min_correction = 0i32;
    for sb in 0..8 {
        let bsum_idx = sb / 2; // bsums covers 16 elements each, so 2 per subblock
        let correction = mins[sb] as i32 * 16 * 2; // 16 elements per group, 2 groups
        min_correction += correction;
        println!(
            "  Subblock {}: min={}, bsum contribution={}",
            sb,
            mins[sb],
            16 * 2
        );
    }
    // Actually, the min correction is based on grouped bsums...
    // Let me recalculate

    // dmin * sum(mins[i] * sum(q8 elements per subblock))
    // sum(q8 per subblock) = 32 elements * 1 = 32
    let min_sum: i32 = mins.iter().map(|&m| m as i32 * 32).sum();
    println!("  Min correction sum = {}", min_sum);
    println!(
        "  Min correction = dmin * {} = {}",
        min_sum,
        0.1 * min_sum as f32
    );

    let expected_result = expected_sum as f32 - 0.1 * min_sum as f32;
    println!(
        "\n  Expected result = {} - {} = {}",
        expected_sum,
        0.1 * min_sum as f32,
        expected_result
    );

    // Call vec_dot function
    let result = unsafe {
        infer_train::backend::arm::vec_dot::vec_dot_q5_k_q8_k(
            &[q5_block],
            &[q8_block],
        )
    };

    println!("\n=== Actual Result ===");
    println!("  vec_dot result = {}", result);
    println!("  Difference = {}", (result - expected_result).abs());
}

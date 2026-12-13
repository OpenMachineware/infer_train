// Debug Q5_K qh layout
// qh layout analysis:
// - qh has 32 bytes, each byte stores high bits for 8 elements
// - For iteration j (0-3):
//   - qh[l].bit(u1) = high bit for element (j*64 + l)
//   - qh[l].bit(u2) = high bit for element (j*64 + 32 + l)
// - u1 starts at 1, shifts left by 2 each iteration
// - u2 starts at 2, shifts left by 2 each iteration

use infer_train::types::{BlockQ5_K, BlockQ8_K, QK_K};

fn main() {
    println!("=== Q5_K qh Layout Analysis ===\n");

    // Test 1: Only bit 0 of each qh byte is set
    println!("=== Test 1: All qh.bit(0) = 1 ===");
    let mut q5_block: BlockQ5_K = unsafe { std::mem::zeroed() };
    let mut q8_block: BlockQ8_K = unsafe { std::mem::zeroed() };

    // Set all 8 scales to 1, all 8 mins to 0
    for i in 0..4 {
        q5_block.scales[i] = 1;
        q5_block.scales[i + 4] = 0;
    }
    for i in 8..12 {
        q5_block.scales[i] = 1; // For scales 4-7
    }
    q5_block.d = half::f16::to_bits(half::f16::from_f32(1.0));
    q5_block.dmin = half::f16::to_bits(half::f16::from_f32(0.0));

    // Set qs to all zeros (low nibble = 0)
    for i in 0..128 {
        q5_block.qs[i] = 0;
    }

    // All qh bytes have bit 0 = 1
    for i in 0..32 {
        q5_block.qh[i] = 0b00000001;
    }

    // Set Q8 values to 1
    q8_block.d = 1.0;
    for i in 0..256 {
        q8_block.qs[i] = 1;
    }
    for g in 0..16 {
        q8_block.bsums[g] = 16;
    }

    // With bit 0 = 1 for all qh bytes:
    // Iteration 0 uses bit 0 for q5h_0 and q5h_1
    // So elements 0-15 and 16-31 get high bit = 1
    // Total: 32 elements with q5 = 16
    let expected1 = 16.0 * 32.0;
    println!("Expected (only bit 0 set): 32 elements * 16 = {}", expected1);

    let result1 = unsafe {
        infer_train::backend::arm::vec_dot::vec_dot_q5_k_q8_k(
            &[q5_block],
            &[q8_block],
        )
    };
    println!("Actual result: {}", result1);
    println!("Difference: {}", (result1 - expected1).abs());

    // Test 2: All bits of each qh byte are set
    println!("\n=== Test 2: All qh bits = 1 ===");
    for i in 0..32 {
        q5_block.qh[i] = 0xFF;
    }

    // With all bits = 1:
    // All 256 elements should have high bit = 1
    // All q5 values = 16
    let expected2 = 16.0 * 256.0;
    println!("Expected (all bits set): 256 elements * 16 = {}", expected2);

    let result2 = unsafe {
        infer_train::backend::arm::vec_dot::vec_dot_q5_k_q8_k(
            &[q5_block],
            &[q8_block],
        )
    };
    println!("Actual result: {}", result2);
    println!("Difference: {}", (result2 - expected2).abs());

    // Test 3: qs = 10 (0xAA), qh all bits set
    println!("\n=== Test 3: qs = 10, all qh bits = 1 ===");
    for i in 0..128 {
        q5_block.qs[i] = 0xAA; // Each nibble = 10
    }

    // q5 = 10 + 16 = 26 for all elements
    let expected3 = 26.0 * 256.0;
    println!("Expected (q5=26): 26 * 256 = {}", expected3);

    let result3 = unsafe {
        infer_train::backend::arm::vec_dot::vec_dot_q5_k_q8_k(
            &[q5_block],
            &[q8_block],
        )
    };
    println!("Actual result: {}", result3);
    println!("Difference: {}", (result3 - expected3).abs());

    // Test 4: qs = 10, qh all zeros
    println!("\n=== Test 4: qs = 10, all qh bits = 0 ===");
    for i in 0..32 {
        q5_block.qh[i] = 0;
    }

    // q5 = 10 for all elements
    let expected4 = 10.0 * 256.0;
    println!("Expected (q5=10): 10 * 256 = {}", expected4);

    let result4 = unsafe {
        infer_train::backend::arm::vec_dot::vec_dot_q5_k_q8_k(
            &[q5_block],
            &[q8_block],
        )
    };
    println!("Actual result: {}", result4);
    println!("Difference: {}", (result4 - expected4).abs());
}

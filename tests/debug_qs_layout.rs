// Debug Q5_K qs layout
// Test to verify that qs bytes map correctly to elements

use infer_train::types::{BlockQ5_K, BlockQ8_K, QK_K};

fn main() {
    println!("=== Q5_K qs Layout Test ===\n");

    let mut q5_block: BlockQ5_K = unsafe { std::mem::zeroed() };
    let mut q8_block: BlockQ8_K = unsafe { std::mem::zeroed() };

    // Set all 8 scales to 1, all 8 mins to 0
    // Encoding:
    // j=0..3: scales[j] = d, scales[j+4] = m
    // j=4..7: d = (scales[j+4] & 0x0F) | ((scales[j-4] >> 6) << 4)
    //         m = (scales[j+4] >> 4) | ((scales[j] >> 6) << 4)
    // For all scale=1, min=0:
    // - scales[0..3] = 1
    // - scales[4..7] = 0 (mins for j<4)
    // - scales[8..11] = 1 (low nibble = scale, high nibble = 0 for min)
    for i in 0..4 {
        q5_block.scales[i] = 1;
        q5_block.scales[i + 4] = 0;
    }
    for i in 8..12 {
        q5_block.scales[i] = 1; // Changed from 0 to 1!
    }
    q5_block.d = half::f16::to_bits(half::f16::from_f32(1.0));
    q5_block.dmin = half::f16::to_bits(half::f16::from_f32(0.0));

    // No high bits
    for i in 0..32 {
        q5_block.qh[i] = 0;
    }

    // Test: set qs[0] = 0x12 (low nibble = 2, high nibble = 1)
    // According to the layout:
    // - qs[0] low nibble should be element 0
    // - qs[0] high nibble should be element 32 (or 64, depending on layout)

    // Let's try different patterns to understand the layout

    // Pattern 1: qs[0] = 0x20, all others 0
    // If low nibble is element 0, then element 0 should have q5 = 2
    q5_block.qs[0] = 0x20; // low nibble = 0, high nibble = 2
    for i in 1..128 {
        q5_block.qs[i] = 0;
    }

    q8_block.d = 1.0;
    for i in 0..256 {
        q8_block.qs[i] = 1;
    }
    for g in 0..16 {
        q8_block.bsums[g] = 16;
    }

    let result1 = unsafe {
        infer_train::backend::arm::vec_dot::vec_dot_q5_k_q8_k(
            &[q5_block],
            &[q8_block],
        )
    };
    println!("Test 1: qs[0] = 0x20 (high nibble = 2)");
    println!("  Result: {}", result1);
    println!("  Expected: If high nibble is element 32, then 2 * 1 = 2");
    println!(
        "  Or: If high nibble is element 0, then 0 (since low nibble = 0)"
    );

    // Pattern 2: qs[0] = 0x02, all others 0
    q5_block.qs[0] = 0x02; // low nibble = 2, high nibble = 0

    let result2 = unsafe {
        infer_train::backend::arm::vec_dot::vec_dot_q5_k_q8_k(
            &[q5_block],
            &[q8_block],
        )
    };
    println!("\nTest 2: qs[0] = 0x02 (low nibble = 2)");
    println!("  Result: {}", result2);
    println!("  Expected: If low nibble is element 0, then 2 * 1 = 2");

    // Pattern 3: qs[0] = 0x22, all others 0
    q5_block.qs[0] = 0x22; // both nibbles = 2

    let result3 = unsafe {
        infer_train::backend::arm::vec_dot::vec_dot_q5_k_q8_k(
            &[q5_block],
            &[q8_block],
        )
    };
    println!("\nTest 3: qs[0] = 0x22 (both nibbles = 2)");
    println!("  Result: {}", result3);
    println!("  Expected: 2 + 2 = 4 (if both elements contribute 2 each)");

    // Pattern 4: All qs = 1, qh = 0
    for i in 0..128 {
        q5_block.qs[i] = 0x11; // both nibbles = 1
    }

    let result4 = unsafe {
        infer_train::backend::arm::vec_dot::vec_dot_q5_k_q8_k(
            &[q5_block],
            &[q8_block],
        )
    };
    println!("\nTest 4: All qs = 0x11 (both nibbles = 1)");
    println!("  Result: {}", result4);
    println!("  Expected: 256 elements * 1 = 256");

    // Pattern 5: qs[0..16] = 1, qs[16..] = 0 (testing first half of first iteration)
    for i in 0..128 {
        q5_block.qs[i] = 0;
    }
    for i in 0..16 {
        q5_block.qs[i] = 0x11;
    }

    let result5 = unsafe {
        infer_train::backend::arm::vec_dot::vec_dot_q5_k_q8_k(
            &[q5_block],
            &[q8_block],
        )
    };
    println!("\nTest 5: qs[0..16] = 0x11, rest = 0");
    println!("  Result: {}", result5);
    println!("  This tests the first 16 bytes of qs.");
    println!("  With 16 bytes, we have 32 elements (low + high nibbles).");
    println!("  Expected: 32 elements * 1 = 32");
}

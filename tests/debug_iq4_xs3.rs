// Debug IQ4_XS scales
use infer_train::backend::arm::vec_dot::vec_dot_iq4_xs_q8_k;
use infer_train::types::{BlockIQ4XS, BlockQ8_K, QK_K};

fn main() {
    // Create a simple block with known scales
    let mut block: BlockIQ4XS = unsafe { std::mem::zeroed() };
    block.d = half::f16::to_bits(half::f16::from_f32(1.0));

    // Set scales: ls = (scales_l_bits | (scales_h_bits << 4)) - 32
    // Let's set scales_h = 0x5555 (all bits 01, so scales_h_bits = 1 for each sub-block)
    // And scales_l = [0x88, 0x88, 0x88, 0x88] (all 8, so scales_l_bits = 8 for each)
    // Then ls = 8 | (1 << 4) - 32 = 24 - 32 = -8
    block.scales_h = 0x5555;
    block.scales_l = [0x88; 4];

    // Set qs to all 0 (kvalues[0] = -127)
    for i in 0..128 {
        block.qs[i] = 0;
    }

    // Create Q8_K block
    let mut q8: BlockQ8_K = unsafe { std::mem::zeroed() };
    q8.d = 1.0;
    for i in 0..256 {
        q8.qs[i] = 1;
    }
    for g in 0..16 {
        let mut sum: i16 = 0;
        for i in 0..16 {
            sum += q8.qs[g * 16 + i] as i16;
        }
        q8.bsums[g] = sum;
    }

    // Compute expected manually:
    // Each sub-block (32 elements) has:
    // - 16 bytes of qs, each byte has 2 4-bit values
    // - qs = 0, so kvalues[0] = -127
    // - q8 = 1 for all
    // - sum = 32 * (-127) * 1 = -4064
    // - With scale d=1, ls=-8: result = -4064 * -8 = 32512
    // - 8 sub-blocks: 8 * 32512 = 260096

    let weights: Vec<BlockIQ4XS> = vec![block];
    let inputs: Vec<BlockQ8_K> = vec![q8];

    let result = vec_dot_iq4_xs_q8_k(&weights, &inputs);
    println!("vec_dot result: {}", result);
    println!("Expected: 260096");

    // Let's also check scales extraction
    println!("\nScales extraction:");
    for ib in 0..8 {
        let scales_l_byte = block.scales_l[ib / 2];
        let scales_l_shift = 4 * (ib % 2);
        let scales_l_bits = (scales_l_byte >> scales_l_shift) & 0x0F;
        let scales_h_bits = (block.scales_h >> (2 * ib)) & 0x03;
        let ls = (scales_l_bits as i32 | (scales_h_bits as i32) << 4) - 32;
        println!(
            "  ib={}: scales_l[{}]={:02x}, shift={}, l_bits={}, h_bits={}, ls={}",
            ib,
            ib / 2,
            scales_l_byte,
            scales_l_shift,
            scales_l_bits,
            scales_h_bits,
            ls
        );
    }

    // Check qs decoding
    println!("\nqs values (first 8 bytes):");
    for i in 0..8 {
        let byte = block.qs[i];
        let lo = byte & 0x0F;
        let hi = (byte >> 4) & 0x0F;
        println!("  qs[{}]: byte={:02x}, lo={}, hi={}", i, byte, lo, hi);
    }

    // kvalues
    const KVALUES: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89,
        113,
    ];
    println!("\nkvalues[0] = {}", KVALUES[0]);
}

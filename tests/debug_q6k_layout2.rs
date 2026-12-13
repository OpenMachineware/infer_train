// Debug Q6_K layout in detail
use infer_train::backend::arm::repack::{
    repack_input_q8_k, repack_weight_q6_k,
};
use infer_train::backend::arm::vec_dot::vec_dot_q6_k_q8_k;
use infer_train::types::{BlockQ6_K, BlockQ8_K, QK_K};

fn main() {
    println!("=== Q6_K Layout Debug ===\n");

    // Create a simple test block
    let mut block = BlockQ6_K {
        d: half::f16::to_bits(half::f16::from_f32(1.0)),
        ql: [0u8; 128],
        qh: [0u8; 64],
        scales: [1i8; 16],
    };

    // Fill ql with pattern: each byte has value equal to its index
    for i in 0..128 {
        block.ql[i] = i as u8;
    }

    // Fill qh with pattern: each byte has value equal to its index
    for i in 0..64 {
        block.qh[i] = i as u8;
    }

    println!("Original block ql[0..16]: {:?}", &block.ql[0..16]);
    println!("Original block ql[48..64]: {:?}", &block.ql[48..64]);
    println!("Original block qh[0..8]: {:?}", &block.qh[0..8]);

    // For sub-block 0 (elements 0-15):
    // - vec_dot uses ql_bits.0 = vld1q_u8(ql + 0) -> ql[0..16]
    // - Low nibble: ql[0..15] & 0x0F = 0, 1, 2, ..., 15 (low nibbles)
    println!("\nSub-block 0 ql (low nibble expected):");
    for e in 0..16 {
        let ql_byte = block.ql[e];
        let low_nib = ql_byte & 0x0F;
        print!("{} ", low_nib);
    }
    println!();

    // For sub-block 4 (elements 64-79):
    // - vec_dot uses ql_bits.0 >> 4 (high nibble of ql[0..16])
    println!("\nSub-block 4 ql (high nibble expected):");
    for e in 0..16 {
        let ql_byte = block.ql[e];
        let high_nib = (ql_byte >> 4) & 0x0F;
        print!("{} ", high_nib);
    }
    println!();

    // Wait, ql[0..15] has values 0, 1, 2, ..., 15
    // Low nibbles: 0, 1, 2, ..., 15
    // High nibbles: 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0

    // For sub-block 1 (elements 16-31):
    // - vec_dot uses ql_bits.1 = vld1q_u8(ql + 16) -> ql[16..32]
    // - Low nibble: ql[16..31] & 0x0F = 0, 1, 2, ..., 15
    println!("\nSub-block 1 ql (low nibble expected):");
    for e in 0..16 {
        let ql_byte = block.ql[16 + e];
        let low_nib = ql_byte & 0x0F;
        print!("{} ", low_nib);
    }
    println!();

    // For sub-block 5 (elements 80-95):
    // - vec_dot uses ql_bits.1 >> 4 (high nibble of ql[16..32])
    println!("\nSub-block 5 ql (high nibble expected):");
    for e in 0..16 {
        let ql_byte = block.ql[16 + e];
        let high_nib = (ql_byte >> 4) & 0x0F;
        print!("{} ", high_nib);
    }
    println!();

    // Now let me check the interleaved format
    let blocks = [block; 8];
    let interleaved = repack_weight_q6_k(&blocks, 8, 256);

    println!("\nInterleaved ql for column 0:");
    // For column 0, src_id = 0
    // i values where i % 8 = 0: i = 0, 8, 16, 24, ...
    // src_offset = (i / 8) * 4: 0, 4, 8, 12, ...
    // dst_offset = i * 4: 0, 32, 64, 96, ...

    // Let's access sub-block 0 for column 0
    // In original: ql[0..16] (low nibble for sb 0)
    // In interleaved: where are ql[0..16] for column 0?
    // i = 0: dst_offset = 0, src_offset = 0, copy ql[0..4] -> interleaved.ql[0..4]
    // i = 8: dst_offset = 32, src_offset = 4, copy ql[4..8] -> interleaved.ql[32..36]
    // i = 16: dst_offset = 64, src_offset = 8, copy ql[8..12] -> interleaved.ql[64..68]
    // i = 24: dst_offset = 96, src_offset = 12, copy ql[12..16] -> interleaved.ql[96..100]

    println!("Interleaved ql[0..4]: {:?}", &interleaved.ql[0..4]);
    println!("Interleaved ql[32..36]: {:?}", &interleaved.ql[32..36]);
    println!("Interleaved ql[64..68]: {:?}", &interleaved.ql[64..68]);
    println!("Interleaved ql[96..100]: {:?}", &interleaved.ql[96..100]);

    // For sub-block 4 (elements 64-79), we need ql[0..16] but HIGH nibble
    // Same bytes as sub-block 0, but we extract high nibble
    println!(
        "\nSub-block 4 should use same ql bytes as sub-block 0, but high nibble:"
    );
    println!("Interleaved ql bytes for sub-block 0 and 4 (column 0):");
    println!("  Bytes 0..4: {:?}", &interleaved.ql[0..4]);
    println!("  Bytes 32..36: {:?}", &interleaved.ql[32..36]);
    println!("  Bytes 64..68: {:?}", &interleaved.ql[64..68]);
    println!("  Bytes 96..100: {:?}", &interleaved.ql[96..100]);

    // Let's trace through the GEMM code's calculation:
    println!("\n=== GEMM Code Trace ===");
    let col = 0;
    for sb in 0..8 {
        println!("\nSub-block {}:", sb);
        let half = sb / 8; // always 0 for sb 0-7
        let block_within_half = sb % 8;
        let ql_nibble_shift = if block_within_half < 4 { 0 } else { 4 };

        println!(
            "  half={}, block_within_half={}, nibble_shift={}",
            half, block_within_half, ql_nibble_shift
        );

        // ql_byte_idx = half * 64 + (block_within_half % 4) * 16 + e
        for e in 0..4 {
            let ql_byte_idx = half * 64 + (block_within_half % 4) * 16 + e;
            let ql_k = ql_byte_idx / 4;
            let ql_i = col + 8 * ql_k;
            let ql_dst_offset = ql_i * 4 + (ql_byte_idx % 4);
            let ql_byte = interleaved.ql[ql_dst_offset];
            let ql_nibble = (ql_byte >> ql_nibble_shift) & 0x0F;

            println!(
                "  e={}: ql_byte_idx={}, ql_k={}, ql_i={}, ql_dst_offset={}, ql_byte={}, ql_nibble={}",
                e, ql_byte_idx, ql_k, ql_i, ql_dst_offset, ql_byte, ql_nibble
            );
        }
    }

    // Now let's compute vec_dot for a simple case
    println!("\n=== Vec_dot Calculation ===");
    let mut input = BlockQ8_K {
        d: 1.0f32,
        qs: [1i8; 256],
        bsums: [16i16; 16], // Each group of 16 sums to 16
    };

    // For each element in sub-block 0:
    // ql_nibble = ql[e] & 0x0F = e (since ql[e] = e)
    // qh_bits = qh[e/4] bits (e%4)*2 to (e%4)*2+1
    // q6_val = ql_nibble | (qh_bits << 4)
    // q6_signed = q6_val - 32
    // dot = sum(q6_signed * q8_val)
    // q8_val = 1 for all

    // For sub-block 0:
    println!("Sub-block 0 calculation:");
    let mut sum_q6 = 0i32;
    for e in 0..16 {
        let ql_byte = block.ql[e]; // = e
        let ql_nibble = ql_byte & 0x0F; // = e & 0xF = e (for e < 16)
        let qh_byte = block.qh[e / 4]; // = e/4 for e = 0..15: 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3
        let qh_bit_shift = (e % 4) * 2; // = 0, 2, 4, 6, 0, 2, 4, 6, ...
        let qh_bits = (qh_byte >> qh_bit_shift) & 0x03;
        let q6_val = ql_nibble | (qh_bits << 4);
        let q6_signed = (q6_val as i8).wrapping_sub(32) as i32;
        sum_q6 += q6_signed;

        if e < 4 {
            println!(
                "  e={}: ql_nibble={}, qh_byte={}, qh_bit_shift={}, qh_bits={}, q6_val={}, q6_signed={}",
                e, ql_nibble, qh_byte, qh_bit_shift, qh_bits, q6_val, q6_signed
            );
        }
    }
    println!("  Sum of q6_signed: {}", sum_q6);
    println!("  Expected dot = sum_q6 * 1 (q8) * 1 (scale) = {}", sum_q6);
}

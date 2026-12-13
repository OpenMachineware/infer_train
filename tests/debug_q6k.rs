// Debug Q6_K GEMM indexing
use infer_train::backend::arm::repack::{repack_q6_k_to_x8, repack_q8_k_to_x4};
use infer_train::types::{BlockQ6_K, BlockQ8_K};

#[test]
fn test_debug_q6k() {
    println!("=== Debug Q6_K GEMM indexing ===\n");

    // Create simple test data
    let mut q6_blocks: [BlockQ6_K; 8] = unsafe { std::mem::zeroed() };
    let mut q8_blocks: [BlockQ8_K; 4] = unsafe { std::mem::zeroed() };

    // Set up Q6_K blocks with known values
    for blk in 0..8 {
        q6_blocks[blk].d = half::f16::to_bits(half::f16::from_f32(1.0));
        // Set all ql to 0x20 (low nibble = 0, high nibble = 2)
        for i in 0..128 {
            q6_blocks[blk].ql[i] = 0x20;
        }
        // Set all qh to 0 (no high bits set)
        for i in 0..64 {
            q6_blocks[blk].qh[i] = 0;
        }
        // Set all scales to 1
        for i in 0..16 {
            q6_blocks[blk].scales[i] = 1;
        }
    }

    // Set up Q8_K blocks
    for tok in 0..4 {
        q8_blocks[tok].d = 1.0;
        for i in 0..256 {
            q8_blocks[tok].qs[i] = 1;
        }
    }

    // Repack
    let q6_x8 = repack_q6_k_to_x8(&q6_blocks);
    let q8_x4 = repack_q8_k_to_x4(&q8_blocks);

    // Check ql values
    println!("First 32 ql values after repack:");
    for i in 0..32 {
        print!("{:02x} ", q6_x8.ql[i]);
        if (i + 1) % 16 == 0 {
            println!();
        }
    }

    // Check qh values
    println!("\nFirst 32 qh values after repack:");
    for i in 0..32 {
        print!("{:02x} ", q6_x8.qh[i]);
        if (i + 1) % 16 == 0 {
            println!();
        }
    }

    // Check scales
    println!("\nFirst 32 scales after repack:");
    for i in 0..32 {
        print!("{} ", q6_x8.scales[i]);
        if (i + 1) % 16 == 0 {
            println!();
        }
    }

    // Simulate GEMM indexing for first few iterations
    println!("\nGEMM indexing test:");
    const BLOCKLEN: usize = 8;
    const NCOLS: usize = 8;
    const BLOCKS_PER_HALF: usize = 64 / BLOCKLEN;

    for k in 0..2 {
        // First 2 iterations
        println!("\nk = {}", k);
        let base_l =
            (k / BLOCKS_PER_HALF) * 128 + (k % BLOCKS_PER_HALF) * BLOCKLEN;
        let base_h = base_l + 64;
        println!("  base_l = {}, base_h = {}", base_l, base_h);

        let scale_idx_l = base_l / 16;
        let scale_idx_h = base_h / 16;
        println!(
            "  scale_idx_l = {}, scale_idx_h = {}",
            scale_idx_l, scale_idx_h
        );

        let qh_shift_l = ((base_l % 128) / 32) * 2;
        let qh_shift_h = ((base_h % 128) / 32) * 2;
        println!("  qh_shift_l = {}, qh_shift_h = {}", qh_shift_l, qh_shift_h);

        let qh_half_l = (base_l / 128) * 32;
        let qh_half_h = (base_h / 128) * 32;
        println!("  qh_half_l = {}, qh_half_h = {}", qh_half_l, qh_half_h);

        // Test ql_pos calculation
        for j in 0..2 {
            // First 2 columns
            for i in 0..2 {
                // First 2 elements
                let ql_pos = k * NCOLS * BLOCKLEN + j * BLOCKLEN + i;
                let l_4 = q6_x8.ql[ql_pos] & 0xF;
                let hi_4 = (q6_x8.ql[ql_pos] >> 4) & 0xF;
                println!(
                    "  j={}, i={}: ql_pos={}, l_4={}, hi_4={}",
                    j, i, ql_pos, l_4, hi_4
                );
            }
        }

        // Test qh calculation
        let j = 0; // Test with first column
        for i in 0..2 {
            let qh_idx_l = qh_half_l + ((base_l + i) % 32);
            let qh_chunk_l = qh_idx_l / BLOCKLEN;
            let qh_pos_l = qh_idx_l % BLOCKLEN;
            let qh_offset_l =
                qh_chunk_l * (BLOCKLEN * NCOLS) + j * BLOCKLEN + qh_pos_l;
            println!(
                "  i={}: qh_idx_l={}, qh_chunk_l={}, qh_pos_l={}, qh_offset_l={}",
                i, qh_idx_l, qh_chunk_l, qh_pos_l, qh_offset_l
            );
        }
    }

    // Calculate expected output
    // Each q6 value: low nibble = 0, high nibble = 2, high bits = 0
    // So q = ((0 << 4) | 0) - 32 = -32 for low part
    // And q = ((0 << 4) | 2) - 32 = -30 for high part
    // With scale = 1 and d = 1, q8 = 1
    // Sum for 16 elements: 16 * (-32) + 16 * (-30) = -512 - 480 = -992
    // For all 16 subblocks: -992 * 16 = -15872 per column
    println!("\nExpected calculation:");
    println!("  q_l = ((0 << 4) | 0) - 32 = -32");
    println!("  q_h = ((0 << 4) | 2) - 32 = -30");
    println!(
        "  Sum per subblock (16 elements): 16*(-32) + 16*(-30) = {}",
        16 * (-32) + 16 * (-30)
    );
    println!("  Total for 16 subblocks: {}", (16 * (-32) + 16 * (-30)) * 16);
}

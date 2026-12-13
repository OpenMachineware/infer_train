// Debug bsums layout for Q5_K interleaved GEMM
use infer_train::backend::arm::repack::repack_q8_k_to_x4;
use infer_train::types::{BlockQ5_K, BlockQ8_K};

#[test]
fn test_debug_bsums() {
    println!("=== Debug bsums layout ===\n");

    // Create test blocks
    let mut q5_blocks: [BlockQ5_K; 8] = unsafe { std::mem::zeroed() };
    let mut q8_blocks: [BlockQ8_K; 4] = unsafe { std::mem::zeroed() };

    // Set up Q8_K blocks with known bsums
    for tok in 0..4 {
        q8_blocks[tok].d = 1.0;
        // Fill qs with known values
        for i in 0..256 {
            q8_blocks[tok].qs[i] = (i % 64) as i8;
        }
        // Calculate bsums: each bsum is sum of 16 consecutive elements
        for sb in 0..16 {
            let mut sum: i16 = 0;
            for i in 0..16 {
                sum += q8_blocks[tok].qs[sb * 16 + i] as i16;
            }
            q8_blocks[tok].bsums[sb] = sum;
        }
    }

    // Print original bsums
    println!("Original Q8_K bsums:");
    for tok in 0..4 {
        print!("  Token {}: ", tok);
        for sb in 0..16 {
            print!("{} ", q8_blocks[tok].bsums[sb]);
        }
        println!();
    }

    // Repack to interleaved format
    let q8_x4 = repack_q8_k_to_x4(&q8_blocks);

    println!("\nRepacked Q8_Kx4 bsums:");
    for i in 0..64 {
        print!("{} ", q8_x4.bsums[i]);
        if (i + 1) % 16 == 0 {
            println!();
        }
    }

    // Simulate vpadd operations
    println!("\nAfter vpadd (my code):");
    for tok in 0..4 {
        let bsums_ptr = &q8_x4.bsums[tok * 16] as *const i16;
        let mut pairwise: [i16; 8] = [0; 8];
        // Load and pairwise add
        for i in 0..8 {
            let a = unsafe { *bsums_ptr.add(i * 2) };
            let b = unsafe { *bsums_ptr.add(i * 2 + 1) };
            pairwise[i] = a + b;
        }
        print!("  Token {}: ", tok);
        for v in pairwise {
            print!("{} ", v);
        }
        println!();

        // Which subblock should use which indices?
        println!("    Subblock mapping:");
        for sb in 0..4 {
            let lo = pairwise[2 * sb];
            let hi = pairwise[2 * sb + 1];
            println!(
                "      sb={} uses [{}]={} and [{}]={}",
                sb,
                2 * sb,
                lo,
                2 * sb + 1,
                hi
            );
        }
    }

    // Calculate what values each subblock SHOULD use
    println!("\nExpected bsums per subblock:");
    for tok in 0..4 {
        for sb in 0..4 {
            // Subblock sb contains elements sb*64 to sb*64+63
            // This spans bsums indices sb*4 to sb*4+3 (each bsum covers 16 elements)
            let bsum_range = sb * 4..sb * 4 + 4;
            let total: i16 = bsum_range.map(|i| q8_blocks[tok].bsums[i]).sum();
            println!(
                "  Token {} Subblock {}: bsums[{}..{}] sum = {}",
                tok,
                sb,
                sb * 4,
                sb * 4 + 3,
                total
            );
        }
    }
}

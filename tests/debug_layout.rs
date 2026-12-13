// Debug qh and qs layout
use infer_train::backend::arm::repack::repack_q5_k_to_x8;
use infer_train::types::{BlockQ5_K, QK_K};

fn main() {
    println!("=== Q5_K Layout Debug ===\n");

    // Create 8 test blocks with known qh and qs values
    let mut input: [BlockQ5_K; 8] = unsafe { std::mem::zeroed() };

    for (block_idx, block) in input.iter_mut().enumerate() {
        // Fill qs with known values: block_idx * 2 for each byte
        for i in 0..128 {
            block.qs[i] =
                (((block_idx * 2) << 4) | ((block_idx * 2 + 1) & 0x0F)) as u8;
        }
        // Fill qh with known values: block_idx for each byte
        for i in 0..32 {
            block.qh[i] = block_idx as u8;
        }
        block.d = half::f16::to_bits(half::f16::from_f32(1.0));
        block.dmin = half::f16::to_bits(half::f16::from_f32(0.0));
        // Fill scales with zeros
        for i in 0..12 {
            block.scales[i] = 0;
        }
    }

    // Repack to interleaved format
    let output = repack_q5_k_to_x8(&input);

    // Print qh layout
    println!("qh layout (first 32 bytes):");
    for i in 0..32 {
        print!("{:3} ", output.qh[i]);
        if (i + 1) % 16 == 0 {
            println!();
        }
    }

    println!("\nqh layout at offsets 0, 16, 64, 80:");
    print!("qh[0..16]:  ");
    for i in 0..16 {
        print!("{:3} ", output.qh[i]);
    }
    println!();
    print!("qh[16..32]: ");
    for i in 16..32 {
        print!("{:3} ", output.qh[i]);
    }
    println!();
    print!("qh[64..80]: ");
    for i in 64..80 {
        print!("{:3} ", output.qh[i]);
    }
    println!();
    print!("qh[80..96]: ");
    for i in 80..96 {
        print!("{:3} ", output.qh[i]);
    }
    println!();

    // Print qs layout
    println!("\nqs layout (all 256 bytes for sb=0, showing key offsets):");
    println!("qs[0..64]:");
    for row in 0..4 {
        print!("  offset {}: ", row * 16);
        for i in 0..16 {
            print!("{:3} ", output.qs[row * 16 + i]);
        }
        println!();
    }
    println!("qs[64..128]:");
    for row in 0..4 {
        print!("  offset {}: ", 64 + row * 16);
        for i in 0..16 {
            print!("{:3} ", output.qs[64 + row * 16 + i]);
        }
        println!();
    }
    println!("qs[128..192]:");
    for row in 0..4 {
        print!("  offset {}: ", 128 + row * 16);
        for i in 0..16 {
            print!("{:3} ", output.qs[128 + row * 16 + i]);
        }
        println!();
    }
    println!("qs[192..256]:");
    for row in 0..4 {
        print!("  offset {}: ", 192 + row * 16);
        for i in 0..16 {
            print!("{:3} ", output.qs[192 + row * 16 + i]);
        }
        println!();
    }
}

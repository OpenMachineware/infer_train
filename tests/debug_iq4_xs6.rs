// Debug Q8_Kx4 interleaved layout
use infer_train::backend::arm::repack::repack_input_q8_k;
use infer_train::types::{BlockQ8_K, QK_K};

fn main() {
    let n_tokens = 4;
    let in_features = 256;

    // Create distinct input for each token
    let mut input: Vec<BlockQ8_K> = Vec::new();
    for token in 0..n_tokens {
        let mut block: BlockQ8_K = unsafe { std::mem::zeroed() };
        block.d = (token + 1) as f32; // 1, 2, 3, 4
        for i in 0..256 {
            block.qs[i] = ((token + 1) * 10 + i % 10) as i8; // Distinct pattern
        }
        for g in 0..16 {
            let mut sum: i16 = 0;
            for i in 0..16 {
                sum += block.qs[g * 16 + i] as i16;
            }
            block.bsums[g] = sum;
        }
        input.push(block);
    }

    // Repack
    let interleaved = repack_input_q8_k(&input, n_tokens, in_features);

    println!("Input d values:");
    for token in 0..n_tokens {
        println!("  token {}: d = {}", token, input[token].d);
    }
    println!("Interleaved d values: {:?}", interleaved[0].d);

    println!("\nInput qs[0..16] for each token:");
    for token in 0..n_tokens {
        print!("  token {}: ", token);
        for i in 0..8 {
            print!("{:3} ", input[token].qs[i]);
        }
        println!();
    }

    println!("\nInterleaved qs[0..32]:");
    for i in 0..32 {
        print!("{:3} ", interleaved[0].qs[i]);
        if (i + 1) % 16 == 0 {
            println!();
        }
    }

    // Verify: interleaved layout should be:
    // qs[0..4] = token0[0], token1[0], token2[0], token3[0]
    // qs[4..8] = token0[1], token1[1], token2[1], token3[1]
    // ...
    println!("\nExpected layout:");
    println!("  qs[0..4] should be token0[0], token1[0], token2[0], token3[0]");
    println!(
        "  Actual: {}, {}, {}, {}",
        input[0].qs[0], input[1].qs[0], input[2].qs[0], input[3].qs[0]
    );
    println!(
        "  Interleaved: {}, {}, {}, {}",
        interleaved[0].qs[0],
        interleaved[0].qs[1],
        interleaved[0].qs[2],
        interleaved[0].qs[3]
    );

    println!(
        "\n  qs[4..8] should be token0[1], token1[1], token2[1], token3[1]"
    );
    println!(
        "  Actual: {}, {}, {}, {}",
        input[0].qs[1], input[1].qs[1], input[2].qs[1], input[3].qs[1]
    );
    println!(
        "  Interleaved: {}, {}, {}, {}",
        interleaved[0].qs[4],
        interleaved[0].qs[5],
        interleaved[0].qs[6],
        interleaved[0].qs[7]
    );
}

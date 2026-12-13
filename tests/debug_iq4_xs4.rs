// Debug IQ4_XS with multiple row groups
use infer_train::backend::arm::interleaved_gemm::gemm_iq4_xs_x8_q8_k_x4;
use infer_train::backend::arm::repack::{
    repack_input_q8_k, repack_weight_iq4_xs,
};
use infer_train::backend::arm::vec_dot::vec_dot_iq4_xs_q8_k;
use infer_train::types::{BlockIQ4XS, BlockQ8_K, QK_K};

fn main() {
    // Test with different scales for each row
    let in_features = 256;
    let out_features = 16; // 16 rows = 2 row groups of 8
    let n_tokens = 8; // 8 tokens = 2 token groups of 4
    let nb = 1; // Each row has 1 block

    // Create weights with distinct scales per row
    let mut weights: Vec<BlockIQ4XS> = Vec::new();
    for row in 0..out_features {
        let mut block: BlockIQ4XS = unsafe { std::mem::zeroed() };
        block.d =
            half::f16::to_bits(half::f16::from_f32(1.0 + row as f32 * 0.1));

        // Different scales per row
        block.scales_h = (row as u16) | ((row as u16 + 1) << 8);
        for i in 0..4 {
            block.scales_l[i] = (row * 10 + i) as u8;
        }

        // Fill qs with all 0s
        for i in 0..128 {
            block.qs[i] = 0;
        }
        weights.push(block);
    }

    // Create inputs with distinct values per token
    let mut input: Vec<BlockQ8_K> = Vec::new();
    for token in 0..n_tokens {
        let mut block: BlockQ8_K = unsafe { std::mem::zeroed() };
        block.d = 1.0 + token as f32 * 0.1;
        for i in 0..256 {
            block.qs[i] = ((token + 1) % 64) as i8;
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

    // Compute expected
    let mut expected: Vec<f32> = vec![0.0; n_tokens * out_features];
    for token in 0..n_tokens {
        let token_input = &input[token..token + 1];
        for row in 0..out_features {
            let row_weights: Vec<BlockIQ4XS> = vec![weights[row]];
            expected[token * out_features + row] =
                vec_dot_iq4_xs_q8_k(&row_weights, token_input);
        }
    }

    // Repack and compute
    let interleaved_weights =
        repack_weight_iq4_xs(&weights, out_features, in_features);
    let input_interleaved = repack_input_q8_k(&input, n_tokens, in_features);

    println!("interleaved_weights length: {}", interleaved_weights.len());
    println!("input_interleaved length: {}", input_interleaved.len());

    let mut result: Vec<f32> = vec![0.0; n_tokens * out_features];
    unsafe {
        gemm_iq4_xs_x8_q8_k_x4(
            &interleaved_weights,
            &input_interleaved,
            &mut result,
            out_features,
            in_features,
            n_tokens,
            1,
        );
    }

    // Compare
    let mut max_error = 0.0f32;
    for token in 0..n_tokens {
        for row in 0..out_features {
            let exp = expected[token * out_features + row];
            let got = result[token * out_features + row];
            let error = (exp - got).abs();
            max_error = max_error.max(error);
            if error > 0.01 {
                println!(
                    "token {} row {}: expected={:.6}, got={:.6}, error={:.6}",
                    token, row, exp, got, error
                );
            }
        }
    }

    println!("\nMax error: {:.6}", max_error);
    if max_error < 0.1 {
        println!("✓ Test passed!");
    } else {
        println!("✗ Test failed!");
    }
}

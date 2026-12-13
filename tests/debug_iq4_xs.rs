// Debug IQ4_XS interleaved GEMM
use infer_train::backend::arm::interleaved_gemm::gemm_iq4_xs_x8_q8_k_x4;
use infer_train::backend::arm::repack::{
    repack_input_q8_k, repack_weight_iq4_xs,
};
use infer_train::backend::arm::vec_dot::vec_dot_iq4_xs_q8_k;
use infer_train::types::{BlockIQ4XS, BlockQ8_K, QK_K};

fn main() {
    // Simple test with 1 block
    let in_features = 256;
    let out_features = 8; // 8 rows
    let n_tokens = 4; // 4 tokens

    // Create a simple weight block with known values
    let mut weights: Vec<BlockIQ4XS> = Vec::new();
    for row in 0..out_features {
        let mut block: BlockIQ4XS = unsafe { std::mem::zeroed() };
        block.d = half::f16::to_bits(half::f16::from_f32(1.0));
        block.scales_h = 0x8888; // All high bits set to 2, so ls = low + 32
        for i in 0..4 {
            block.scales_l[i] = 0x88; // Each byte has two 4-bit scales = 8
        }
        // Fill qs with all 0s (kvalues[0] = -127)
        for i in 0..128 {
            block.qs[i] = 0;
        }
        weights.push(block);
    }

    // Create simple input
    let mut input: Vec<BlockQ8_K> = Vec::new();
    for token in 0..n_tokens {
        let mut block: BlockQ8_K = unsafe { std::mem::zeroed() };
        block.d = 1.0;
        for i in 0..256 {
            block.qs[i] = 1; // All ones
        }
        // Compute bsums
        for g in 0..16 {
            let mut sum: i16 = 0;
            for i in 0..16 {
                sum += block.qs[g * 16 + i] as i16;
            }
            block.bsums[g] = sum;
        }
        input.push(block);
    }

    // Compute expected using vec_dot
    println!("Expected (vec_dot):");
    for token in 0..n_tokens {
        let token_input = &input[token..token + 1];
        for row in 0..out_features {
            let row_weights: Vec<BlockIQ4XS> = vec![weights[row]];
            let result = vec_dot_iq4_xs_q8_k(&row_weights, token_input);
            println!("  token {} row {}: {:.6}", token, row, result);
        }
    }

    // Compute using interleaved GEMM
    let interleaved_weights =
        repack_weight_iq4_xs(&weights, out_features, in_features);
    let input_interleaved = repack_input_q8_k(&input, n_tokens, in_features);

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

    println!("\nGot (GEMM):");
    for token in 0..n_tokens {
        for row in 0..out_features {
            println!(
                "  token {} row {}: {:.6}",
                token,
                row,
                result[token * out_features + row]
            );
        }
    }

    // Check errors
    println!("\nErrors:");
    let mut max_error = 0.0f32;
    for token in 0..n_tokens {
        let token_input = &input[token..token + 1];
        for row in 0..out_features {
            let row_weights: Vec<BlockIQ4XS> = vec![weights[row]];
            let expected = vec_dot_iq4_xs_q8_k(&row_weights, token_input);
            let got = result[token * out_features + row];
            let error = (expected - got).abs();
            max_error = max_error.max(error);
            println!(
                "  token {} row {}: expected={:.6}, got={:.6}, error={:.6}",
                token, row, expected, got, error
            );
        }
    }
    println!("\nMax error: {:.6}", max_error);
}

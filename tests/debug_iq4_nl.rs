// Debug IQ4_NL interleaved GEMM
use infer_train::backend::arm::interleaved_gemm::gemm_iq4_nl_4x4_q8_0;
use infer_train::backend::arm::repack::{
    repack_input_q8_0, repack_weight_iq4_nl,
};
use infer_train::backend::arm::vec_dot::vec_dot_iq4_nl_q8_0;
use infer_train::types::{BlockIQ4NL, BlockQ8_0};

const KVALUES_IQ4NL_I8: [i8; 16] =
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

fn main() {
    // Test with multiple blocks (same as test_all_interleaved_gemm)
    let in_features = 256; // 8 blocks
    let out_features = 16; // 16 rows
    let n_tokens = 8; // 8 tokens

    let nb = in_features / 32; // 8 blocks

    // Create weight blocks with random values
    let mut weights: Vec<BlockIQ4NL> = Vec::new();
    for row in 0..out_features {
        for b in 0..nb {
            let mut block = BlockIQ4NL { d: 0, qs: [0u8; 16] };
            block.d = half::f16::to_bits(half::f16::from_f32(
                0.1 + (row % 10) as f32 * 0.1,
            ));
            // Fill with some pattern
            for i in 0..16 {
                block.qs[i] = ((row * 10 + b + i) % 256) as u8;
            }
            weights.push(block);
        }
    }

    // Create input
    let mut input: Vec<BlockQ8_0> = Vec::new();
    for token in 0..n_tokens {
        for b in 0..nb {
            let mut block = BlockQ8_0 { d: 0, qs: [0i8; 32] };
            block.d = half::f16::to_bits(half::f16::from_f32(
                0.1 + (token % 10) as f32 * 0.1,
            ));
            for i in 0..32 {
                block.qs[i] = ((token * 10 + b + i) % 127) as i8;
            }
            input.push(block);
        }
    }

    // Compute expected using vec_dot
    println!("Computing expected...");
    let mut expected: Vec<f32> = vec![0.0; n_tokens * out_features];
    for token in 0..n_tokens {
        let token_input = &input[token * nb..(token + 1) * nb];
        for row in 0..out_features {
            let row_weights: Vec<BlockIQ4NL> =
                weights[row * nb..(row + 1) * nb].to_vec();
            expected[token * out_features + row] =
                vec_dot_iq4_nl_q8_0(&row_weights, token_input);
        }
    }

    // Compute using interleaved GEMM
    let interleaved_weights =
        repack_weight_iq4_nl(&weights, out_features, in_features);
    let input_interleaved = repack_input_q8_0(&input, n_tokens, in_features);

    let mut result: Vec<f32> = vec![0.0; n_tokens * out_features];
    unsafe {
        gemm_iq4_nl_4x4_q8_0(
            &interleaved_weights,
            &input_interleaved,
            &mut result,
            out_features,
            in_features,
            n_tokens,
        );
    }

    // Check errors
    println!("\nChecking errors...");
    let mut max_error = 0.0f32;
    let mut max_rel_error = 0.0f32;
    for token in 0..n_tokens {
        for row in 0..out_features {
            let exp = expected[token * out_features + row];
            let got = result[token * out_features + row];
            let error = (exp - got).abs();
            max_error = max_error.max(error);
            if exp.abs() > 1.0 {
                let rel_error = error / exp.abs();
                max_rel_error = max_rel_error.max(rel_error);
            }
            if error > 100.0 {
                println!(
                    "  Large error: token {} row {}: expected={:.6}, got={:.6}, error={:.6}",
                    token, row, exp, got, error
                );
            }
        }
    }

    println!("\nMax absolute error: {:.6}", max_error);
    println!("Max relative error: {:.4}%", max_rel_error * 100.0);
    if max_error < 0.1 {
        println!("✓ IQ4_NL test passed!");
    } else {
        println!("✗ IQ4_NL test failed!");
    }
}

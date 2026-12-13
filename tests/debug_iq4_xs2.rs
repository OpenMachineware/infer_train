// Debug IQ4_XS with random data
use infer_train::backend::arm::interleaved_gemm::gemm_iq4_xs_x8_q8_k_x4;
use infer_train::backend::arm::repack::{
    repack_input_q8_k, repack_weight_iq4_xs,
};
use infer_train::backend::arm::vec_dot::vec_dot_iq4_xs_q8_k;
use infer_train::types::{BlockIQ4XS, BlockQ8_K, QK_K};

fn main() {
    // Test with random data
    let in_features = 256;
    let out_features = 16; // 16 rows = 2 row groups
    let n_tokens = 8; // 8 tokens = 2 token groups
    let nb = in_features / QK_K;

    // Simple RNG
    let mut rng = 12345u32;
    let next_u8 = |rng: &mut u32| {
        *rng = rng.wrapping_mul(1103515245).wrapping_add(12345);
        (*rng >> 16) as u8
    };
    let next_i8 = |rng: &mut u32| {
        *rng = rng.wrapping_mul(1103515245).wrapping_add(12345);
        ((*rng >> 16) as i8) % 64
    };

    // Create weight matrix (simple test: each row has 1 block)
    let mut weights: Vec<BlockIQ4XS> = Vec::new();
    for row in 0..out_features {
        let mut block: BlockIQ4XS = unsafe { std::mem::zeroed() };
        block.d = half::f16::to_bits(half::f16::from_f32(
            0.5 + (row % 10) as f32 * 0.1,
        ));
        block.scales_h =
            (next_u8(&mut rng) as u16) | ((next_u8(&mut rng) as u16) << 8);
        for i in 0..4 {
            block.scales_l[i] = next_u8(&mut rng);
        }
        for i in 0..128 {
            block.qs[i] = next_u8(&mut rng);
        }
        weights.push(block);
    }

    // Create input matrix
    let mut input: Vec<BlockQ8_K> = Vec::new();
    for token in 0..n_tokens {
        let mut block: BlockQ8_K = unsafe { std::mem::zeroed() };
        block.d = 0.3 + (token % 5) as f32 * 0.1;
        for i in 0..256 {
            block.qs[i] = next_i8(&mut rng);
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
    println!("Computing expected results...");
    let mut expected: Vec<f32> = vec![0.0; n_tokens * out_features];
    for token in 0..n_tokens {
        let token_input = &input[token..token + 1];
        for row in 0..out_features {
            let row_weights: Vec<BlockIQ4XS> = vec![weights[row]];
            expected[token * out_features + row] =
                vec_dot_iq4_xs_q8_k(&row_weights, token_input);
        }
    }

    // Repack and compute using GEMM
    println!("Computing GEMM results...");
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

    // Compare
    let mut max_error = 0.0f32;
    let mut max_rel_error = 0.0f32;
    let mut error_count = 0;
    for token in 0..n_tokens {
        for row in 0..out_features {
            let exp = expected[token * out_features + row];
            let got = result[token * out_features + row];
            let error = (exp - got).abs();
            max_error = max_error.max(error);
            if exp.abs() > 1.0 {
                let rel_error = error / exp.abs();
                max_rel_error = max_rel_error.max(rel_error);
                if rel_error > 0.1 {
                    error_count += 1;
                    if error_count <= 5 {
                        println!(
                            "Large error at token {} row {}: expected={:.6}, got={:.6}, rel_error={:.2}%",
                            token,
                            row,
                            exp,
                            got,
                            rel_error * 100.0
                        );
                    }
                }
            }
        }
    }

    println!("\nMax absolute error: {:.6}", max_error);
    println!("Max relative error: {:.2}%", max_rel_error * 100.0);
    println!("Errors > 10%: {}", error_count);

    if max_rel_error < 0.1 {
        println!("✓ IQ4_XS test passed!");
    } else {
        println!("✗ IQ4_XS test failed!");
    }
}

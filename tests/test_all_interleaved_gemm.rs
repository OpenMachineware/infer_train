// Test all interleaved GEMM formats for correctness
use infer_train::backend::arm::interleaved_gemm::{
    gemm_iq4_nl_4x4_q8_0, gemm_iq4_xs_x8_q8_k_x4, gemm_q4_0_4x4_q8_0,
    gemm_q4_k_x8_q8_k_x4, gemm_q5_k_x8_q8_k_x4, gemm_q6_k_x8_q8_k_x4,
};
use infer_train::backend::arm::repack::{
    repack_input_q8_0, repack_input_q8_k, repack_weight_iq4_nl,
    repack_weight_iq4_xs, repack_weight_q4_0, repack_weight_q4_k,
    repack_weight_q5_k, repack_weight_q6_k,
};
use infer_train::backend::arm::vec_dot::{
    vec_dot_iq4_nl_q8_0, vec_dot_iq4_xs_q8_k, vec_dot_q4_0_q8_0,
    vec_dot_q4_k_q8_k, vec_dot_q5_k_q8_k, vec_dot_q6_k_q8_k,
};
use infer_train::types::{
    BlockIQ4NL, BlockIQ4XS, BlockQ4_0, BlockQ4_K, BlockQ5_K, BlockQ6_K,
    BlockQ8_0, BlockQ8_K, QK_K,
};

fn fill_q8_k_random(block: &mut BlockQ8_K, seed: u32) {
    let mut rng = seed;
    let next_i8 = |rng: &mut u32| {
        *rng = rng.wrapping_mul(1103515245).wrapping_add(12345);
        ((*rng >> 16) as i8) % 64
    };

    block.d = 0.3 + (seed % 5) as f32 * 0.1;
    for i in 0..256 {
        block.qs[i] = next_i8(&mut rng);
    }
    for g in 0..16 {
        let mut sum: i16 = 0;
        for i in 0..16 {
            sum += block.qs[g * 16 + i] as i16;
        }
        block.bsums[g] = sum;
    }
}

fn fill_q4_k_random(block: &mut BlockQ4_K, seed: u32) {
    let mut rng = seed;
    let next = |rng: &mut u32| {
        *rng = rng.wrapping_mul(1103515245).wrapping_add(12345);
        (*rng >> 16) as u8
    };

    block.d =
        half::f16::to_bits(half::f16::from_f32(0.5 + (seed % 10) as f32 * 0.1));
    block.dmin =
        half::f16::to_bits(half::f16::from_f32(0.1 + (seed % 5) as f32 * 0.05));

    let mut scales = [0u8; 8];
    let mut mins = [0u8; 8];
    for i in 0..8 {
        scales[i] = next(&mut rng) % 64;
        mins[i] = next(&mut rng) % 64;
    }

    for j in 0..4 {
        block.scales[j] = scales[j] & 0x3F;
        block.scales[j + 4] = mins[j] & 0x3F;
    }
    for j in 4..8 {
        block.scales[j + 4] = (scales[j] & 0x0F) | ((mins[j] & 0x0F) << 4);
        block.scales[j - 4] |= (scales[j] >> 4) << 6;
        block.scales[j] |= (mins[j] >> 4) << 6;
    }

    for i in 0..128 {
        block.qs[i] = next(&mut rng);
    }
}

fn fill_q5_k_random(block: &mut BlockQ5_K, seed: u32) {
    let mut rng = seed;
    let next = |rng: &mut u32| {
        *rng = rng.wrapping_mul(1103515245).wrapping_add(12345);
        (*rng >> 16) as u8
    };

    block.d =
        half::f16::to_bits(half::f16::from_f32(0.5 + (seed % 10) as f32 * 0.1));
    block.dmin =
        half::f16::to_bits(half::f16::from_f32(0.1 + (seed % 5) as f32 * 0.05));

    let mut scales = [0u8; 8];
    let mut mins = [0u8; 8];
    for i in 0..8 {
        scales[i] = next(&mut rng) % 64;
        mins[i] = next(&mut rng) % 64;
    }

    for j in 0..4 {
        block.scales[j] = scales[j] & 0x3F;
        block.scales[j + 4] = mins[j] & 0x3F;
    }
    for j in 4..8 {
        block.scales[j + 4] = (scales[j] & 0x0F) | ((mins[j] & 0x0F) << 4);
        block.scales[j - 4] |= (scales[j] >> 4) << 6;
        block.scales[j] |= (mins[j] >> 4) << 6;
    }

    for i in 0..128 {
        block.qs[i] = next(&mut rng);
    }
    for i in 0..32 {
        block.qh[i] = next(&mut rng);
    }
}

fn fill_q6_k_random(block: &mut BlockQ6_K, seed: u32) {
    let mut rng = seed;
    let next = |rng: &mut u32| {
        *rng = rng.wrapping_mul(1103515245).wrapping_add(12345);
        (*rng >> 16) as u8
    };
    let next_i8 = |rng: &mut u32| {
        *rng = rng.wrapping_mul(1103515245).wrapping_add(12345);
        ((*rng >> 16) as i8) % 64
    };

    block.d =
        half::f16::to_bits(half::f16::from_f32(0.5 + (seed % 10) as f32 * 0.1));

    for i in 0..128 {
        block.ql[i] = next(&mut rng);
    }
    for i in 0..64 {
        block.qh[i] = next(&mut rng);
    }
    for i in 0..16 {
        block.scales[i] = next_i8(&mut rng);
    }
}

fn test_q4_k_interleaved_gemm() {
    println!("\n=== Q4_K Interleaved GEMM Test ===\n");

    let in_features = 256;
    let out_features = 16;
    let n_tokens = 8;
    let nb = in_features / QK_K;

    let mut weights: Vec<BlockQ4_K> = Vec::new();
    for row in 0..out_features {
        let mut block = unsafe { std::mem::zeroed() };
        fill_q4_k_random(&mut block, (row * 1000 + 42) as u32);
        weights.push(block);
    }

    let mut input: Vec<BlockQ8_K> = Vec::new();
    for token in 0..n_tokens {
        for _ in 0..nb {
            let mut block = unsafe { std::mem::zeroed() };
            fill_q8_k_random(&mut block, (token * 1000 + 123) as u32);
            input.push(block);
        }
    }

    let mut expected: Vec<f32> = vec![0.0; n_tokens * out_features];
    for token in 0..n_tokens {
        let token_input = &input[token * nb..(token + 1) * nb];
        for row in 0..out_features {
            let row_weights: Vec<BlockQ4_K> = vec![weights[row]];
            expected[token * out_features + row] =
                vec_dot_q4_k_q8_k(&row_weights, token_input);
        }
    }

    let interleaved_weights =
        repack_weight_q4_k(&weights, out_features, in_features);
    let input_interleaved = repack_input_q8_k(&input, n_tokens, in_features);

    let mut result: Vec<f32> = vec![0.0; n_tokens * out_features];
    unsafe {
        gemm_q4_k_x8_q8_k_x4(
            &interleaved_weights,
            &input_interleaved,
            &mut result,
            out_features,
            in_features,
            n_tokens,
            1,
        );
    }

    let mut max_error = 0.0f32;
    for token in 0..n_tokens {
        for row in 0..out_features {
            let exp = expected[token * out_features + row];
            let got = result[token * out_features + row];
            let error = (exp - got).abs();
            max_error = max_error.max(error);
        }
    }

    println!("Max error: {:.6}", max_error);
    if max_error < 0.1 {
        println!("✓ Q4_K interleaved GEMM test passed!");
    } else {
        println!("✗ Q4_K interleaved GEMM test failed!");
    }
}

fn test_q5_k_interleaved_gemm() {
    println!("\n=== Q5_K Interleaved GEMM Test ===\n");

    let in_features = 256;
    let out_features = 16;
    let n_tokens = 8;
    let nb = in_features / QK_K;

    let mut weights: Vec<BlockQ5_K> = Vec::new();
    for row in 0..out_features {
        let mut block = unsafe { std::mem::zeroed() };
        fill_q5_k_random(&mut block, (row * 1000 + 42) as u32);
        weights.push(block);
    }

    let mut input: Vec<BlockQ8_K> = Vec::new();
    for token in 0..n_tokens {
        for _ in 0..nb {
            let mut block = unsafe { std::mem::zeroed() };
            fill_q8_k_random(&mut block, (token * 1000 + 123) as u32);
            input.push(block);
        }
    }

    let mut expected: Vec<f32> = vec![0.0; n_tokens * out_features];
    for token in 0..n_tokens {
        let token_input = &input[token * nb..(token + 1) * nb];
        for row in 0..out_features {
            let row_weights: Vec<BlockQ5_K> = vec![weights[row]];
            expected[token * out_features + row] =
                vec_dot_q5_k_q8_k(&row_weights, token_input);
        }
    }

    let interleaved_weights =
        repack_weight_q5_k(&weights, out_features, in_features);
    let input_interleaved = repack_input_q8_k(&input, n_tokens, in_features);

    let mut result: Vec<f32> = vec![0.0; n_tokens * out_features];
    unsafe {
        gemm_q5_k_x8_q8_k_x4(
            &interleaved_weights,
            &input_interleaved,
            &mut result,
            out_features,
            in_features,
            n_tokens,
            1,
        );
    }

    let mut max_error = 0.0f32;
    for token in 0..n_tokens {
        for row in 0..out_features {
            let exp = expected[token * out_features + row];
            let got = result[token * out_features + row];
            let error = (exp - got).abs();
            max_error = max_error.max(error);
        }
    }

    println!("Max error: {:.6}", max_error);
    if max_error < 0.1 {
        println!("✓ Q5_K interleaved GEMM test passed!");
    } else {
        println!("✗ Q5_K interleaved GEMM test failed!");
    }
}

fn test_q6_k_interleaved_gemm() {
    println!("\n=== Q6_K Interleaved GEMM Test ===\n");

    let in_features = 256;
    let out_features = 16;
    let n_tokens = 8;
    let nb = in_features / QK_K;

    let mut weights: Vec<BlockQ6_K> = Vec::new();
    for row in 0..out_features {
        let mut block = unsafe { std::mem::zeroed() };
        fill_q6_k_random(&mut block, (row * 1000 + 42) as u32);
        weights.push(block);
    }

    let mut input: Vec<BlockQ8_K> = Vec::new();
    for token in 0..n_tokens {
        for _ in 0..nb {
            let mut block = unsafe { std::mem::zeroed() };
            fill_q8_k_random(&mut block, (token * 1000 + 123) as u32);
            input.push(block);
        }
    }

    let mut expected: Vec<f32> = vec![0.0; n_tokens * out_features];
    for token in 0..n_tokens {
        let token_input = &input[token * nb..(token + 1) * nb];
        for row in 0..out_features {
            let row_weights: Vec<BlockQ6_K> = vec![weights[row]];
            expected[token * out_features + row] =
                vec_dot_q6_k_q8_k(&row_weights, token_input);
        }
    }

    let interleaved_weights =
        repack_weight_q6_k(&weights, out_features, in_features);
    let input_interleaved = repack_input_q8_k(&input, n_tokens, in_features);

    let mut result: Vec<f32> = vec![0.0; n_tokens * out_features];
    unsafe {
        gemm_q6_k_x8_q8_k_x4(
            &interleaved_weights,
            &input_interleaved,
            &mut result,
            out_features,
            in_features,
            n_tokens,
            1,
        );
    }

    let mut max_error = 0.0f32;
    for token in 0..n_tokens {
        for row in 0..out_features {
            let exp = expected[token * out_features + row];
            let got = result[token * out_features + row];
            let error = (exp - got).abs();
            max_error = max_error.max(error);
        }
    }

    println!("Max error: {:.6}", max_error);
    if max_error < 0.1 {
        println!("✓ Q6_K interleaved GEMM test passed!");
    } else {
        println!("✗ Q6_K interleaved GEMM test failed!");
    }
}

// ============================================================================
// Q4_0 Tests (32 elements per block, 4-bit quantization)
// ============================================================================

fn fill_q4_0_random(block: &mut BlockQ4_0, seed: u32) {
    let mut rng = seed;
    let next = |rng: &mut u32| {
        *rng = rng.wrapping_mul(1103515245).wrapping_add(12345);
        (*rng >> 16) as u8
    };

    // Random scale
    let scale = 0.1 + (seed % 10) as f32 * 0.1;
    block.d = half::f16::to_bits(half::f16::from_f32(scale));

    // Random 4-bit values (packed 2 per byte)
    for i in 0..16 {
        block.qs[i] = next(&mut rng);
    }
}

fn fill_q8_0_random(block: &mut BlockQ8_0, seed: u32) {
    let mut rng = seed;
    let next_i8 = |rng: &mut u32| {
        *rng = rng.wrapping_mul(1103515245).wrapping_add(12345);
        ((*rng >> 16) as i8) % 127
    };

    // Random scale
    let scale = 0.1 + (seed % 10) as f32 * 0.1;
    block.d = half::f16::to_bits(half::f16::from_f32(scale));

    // Random 8-bit values
    for i in 0..32 {
        block.qs[i] = next_i8(&mut rng);
    }
}

fn test_q4_0_interleaved_gemm() {
    println!("\n=== Q4_0 Interleaved GEMM Test ===\n");

    // Q4_0 uses 32 elements per block (QK4 = 32)
    const QK4: usize = 32;
    let in_features = 256;
    let out_features = 16; // Must be multiple of 4 for interleaved
    let n_tokens = 8; // Must be multiple of 4 for interleaved

    let nb = in_features / QK4;

    // Create weight matrix
    let mut weights: Vec<BlockQ4_0> = Vec::new();
    for row in 0..out_features {
        for b in 0..nb {
            let mut block = BlockQ4_0 { d: 0, qs: [0u8; 16] };
            fill_q4_0_random(&mut block, (row * 1000 + b * 100 + 42) as u32);
            weights.push(block);
        }
    }

    // Create input matrix
    let mut input: Vec<BlockQ8_0> = Vec::new();
    for token in 0..n_tokens {
        for b in 0..nb {
            let mut block = BlockQ8_0 { d: 0, qs: [0i8; 32] };
            fill_q8_0_random(&mut block, (token * 1000 + b * 100 + 123) as u32);
            input.push(block);
        }
    }

    // Compute expected results using vec_dot
    let mut expected: Vec<f32> = vec![0.0; n_tokens * out_features];
    for token in 0..n_tokens {
        let token_input = &input[token * nb..(token + 1) * nb];
        for row in 0..out_features {
            let row_weights: Vec<BlockQ4_0> =
                weights[row * nb..(row + 1) * nb].to_vec();
            expected[token * out_features + row] =
                vec_dot_q4_0_q8_0(&row_weights, token_input);
        }
    }

    // Repack and compute
    let interleaved_weights =
        repack_weight_q4_0(&weights, out_features, in_features);
    let input_interleaved = repack_input_q8_0(&input, n_tokens, in_features);

    let mut result: Vec<f32> = vec![0.0; n_tokens * out_features];
    unsafe {
        gemm_q4_0_4x4_q8_0(
            &interleaved_weights,
            &input_interleaved,
            &mut result,
            out_features,
            in_features,
            n_tokens,
            1,
        );
    }

    // Verify
    let mut max_error = 0.0f32;
    for token in 0..n_tokens {
        for row in 0..out_features {
            let exp = expected[token * out_features + row];
            let got = result[token * out_features + row];
            let error = (exp - got).abs();
            max_error = max_error.max(error);
        }
    }

    println!("Max error: {:.6}", max_error);
    if max_error < 0.1 {
        println!("✓ Q4_0 interleaved GEMM test passed!");
    } else {
        println!("✗ Q4_0 interleaved GEMM test failed!");
    }
}

fn main() {
    test_q4_k_interleaved_gemm();
    test_q5_k_interleaved_gemm();
    test_q6_k_interleaved_gemm();
    test_q4_0_interleaved_gemm();
    test_iq4_xs_interleaved_gemm();
    test_iq4_nl_interleaved_gemm();
}

// ============================================================================
// IQ4_XS Tests (256 elements per block, 4-bit nonlinear quantization)
// ============================================================================

fn fill_iq4_xs_random(block: &mut BlockIQ4XS, seed: u32) {
    let mut rng = seed;
    let next = |rng: &mut u32| {
        *rng = rng.wrapping_mul(1103515245).wrapping_add(12345);
        (*rng >> 16) as u8
    };

    // Random scale
    block.d =
        half::f16::to_bits(half::f16::from_f32(0.5 + (seed % 10) as f32 * 0.1));

    // Random scales_h and scales_l
    block.scales_h = (next(&mut rng) as u16) | ((next(&mut rng) as u16) << 8);
    for i in 0..4 {
        block.scales_l[i] = next(&mut rng);
    }

    // Random qs (4-bit values)
    for i in 0..128 {
        block.qs[i] = next(&mut rng);
    }
}

fn test_iq4_xs_interleaved_gemm() {
    println!("\n=== IQ4_XS Interleaved GEMM Test ===\n");

    let in_features = 256;
    let out_features = 16; // Must be multiple of 8 for interleaved
    let n_tokens = 8; // Must be multiple of 4 for interleaved

    let nb = in_features / QK_K;

    // Create weight matrix
    let mut weights: Vec<BlockIQ4XS> = Vec::new();
    for row in 0..out_features {
        let mut block = unsafe { std::mem::zeroed() };
        fill_iq4_xs_random(&mut block, (row * 1000 + 42) as u32);
        weights.push(block);
    }

    // Create input matrix (using Q8_K)
    let mut input: Vec<BlockQ8_K> = Vec::new();
    for token in 0..n_tokens {
        for _ in 0..nb {
            let mut block = unsafe { std::mem::zeroed() };
            fill_q8_k_random(&mut block, (token * 1000 + 123) as u32);
            input.push(block);
        }
    }

    // Compute expected results using vec_dot
    let mut expected: Vec<f32> = vec![0.0; n_tokens * out_features];
    for token in 0..n_tokens {
        let token_input = &input[token * nb..(token + 1) * nb];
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

    // Verify (use relative error for IQ4_XS since values can be large)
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
        }
    }

    println!("Max absolute error: {:.6}", max_error);
    println!("Max relative error: {:.4}%", max_rel_error * 100.0);
    if max_rel_error < 0.001 {
        println!("✓ IQ4_XS interleaved GEMM test passed!");
    } else {
        println!("✗ IQ4_XS interleaved GEMM test failed!");
    }
}

// ============================================================================
// IQ4_NL Tests (32 elements per block, 4-bit nonlinear quantization)
// ============================================================================

/// KVALUES lookup table for IQ4_NL
const KVALUES_IQ4NL_I8: [i8; 16] =
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

fn fill_iq4_nl_random(block: &mut BlockIQ4NL, seed: u32) {
    let mut rng = seed;
    let next = |rng: &mut u32| {
        *rng = rng.wrapping_mul(1103515245).wrapping_add(12345);
        (*rng >> 16) as u8
    };

    // Random scale
    let scale = 0.1 + (seed % 10) as f32 * 0.1;
    block.d = half::f16::to_bits(half::f16::from_f32(scale));

    // Random 4-bit values (packed 2 per byte)
    for i in 0..16 {
        block.qs[i] = next(&mut rng);
    }
}

fn test_iq4_nl_interleaved_gemm() {
    println!("\n=== IQ4_NL Interleaved GEMM Test ===\n");

    // IQ4_NL uses 32 elements per block (same as Q4_0)
    const QK4_NL: usize = 32;
    let in_features = 256;
    let out_features = 16; // Must be multiple of 4 for interleaved
    let n_tokens = 8; // Must be multiple of 4 for interleaved

    let nb = in_features / QK4_NL;

    // Create weight matrix
    let mut weights: Vec<BlockIQ4NL> = Vec::new();
    for row in 0..out_features {
        for b in 0..nb {
            let mut block = BlockIQ4NL { d: 0, qs: [0u8; 16] };
            fill_iq4_nl_random(&mut block, (row * 1000 + b * 100 + 42) as u32);
            weights.push(block);
        }
    }

    // Create input matrix (using Q8_0)
    let mut input: Vec<BlockQ8_0> = Vec::new();
    for token in 0..n_tokens {
        for b in 0..nb {
            let mut block = BlockQ8_0 { d: 0, qs: [0i8; 32] };
            let mut rng = (token * 1000 + b * 100 + 123) as u32;
            let next_i8 = |rng: &mut u32| {
                *rng = rng.wrapping_mul(1103515245).wrapping_add(12345);
                ((*rng >> 16) as i8) % 127
            };
            block.d = half::f16::to_bits(half::f16::from_f32(
                0.1 + (token % 10) as f32 * 0.1,
            ));
            for i in 0..32 {
                block.qs[i] = next_i8(&mut rng);
            }
            input.push(block);
        }
    }

    // Compute expected results using vec_dot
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

    // Repack and compute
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

    // Verify
    let mut max_error = 0.0f32;
    for token in 0..n_tokens {
        for row in 0..out_features {
            let exp = expected[token * out_features + row];
            let got = result[token * out_features + row];
            let error = (exp - got).abs();
            max_error = max_error.max(error);
        }
    }

    println!("Max error: {:.6}", max_error);
    if max_error < 0.1 {
        println!("✓ IQ4_NL interleaved GEMM test passed!");
    } else {
        println!("✗ IQ4_NL interleaved GEMM test failed!");
    }
}

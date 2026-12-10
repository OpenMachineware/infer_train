// Test interleaved GEMM correctness
// Compare interleaved GEMM against sequential GEMM

use infer_train::backend::arm::interleaved_gemm::{
    gemm_q4_k_x8_q8_k_x4, gemm_q5_k_x8_q8_k_x4, gemm_q6_k_8x4_q8_k_x4,
};
use infer_train::backend::arm::repack::{
    repack_input_q8_k, repack_weight_q4_k, repack_weight_q5_k,
    repack_weight_q6_k,
};
use infer_train::backend::arm::vec_dot::{
    vec_dot_q4_k_q8_k, vec_dot_q5_k_q8_k, vec_dot_q6_k_q8_k,
};
use infer_train::types::{BlockQ4_K, BlockQ5_K, BlockQ6_K, BlockQ8_K, QK_K};

fn fill_q4_k_random(block: &mut BlockQ4_K, seed: u32) {
    let mut rng = seed;
    let next = |rng: &mut u32| {
        *rng = rng.wrapping_mul(1103515245).wrapping_add(12345);
        (*rng >> 16) as u8
    };

    // Set scale and min (f16)
    block.d =
        half::f16::to_bits(half::f16::from_f32(0.5 + (seed % 10) as f32 * 0.1));
    block.dmin =
        half::f16::to_bits(half::f16::from_f32(0.1 + (seed % 5) as f32 * 0.05));

    // Generate 8 subblocks' scales and mins (each 6-bit, 0-63)
    // Following reference's quantize_row_q4_K_ref encoding (same as Q5_K)
    let mut scales = [0u8; 8];
    let mut mins = [0u8; 8];
    for i in 0..8 {
        scales[i] = next(&mut rng) % 64;
        mins[i] = next(&mut rng) % 64;
    }

    // Encode scales and mins into 12 bytes following reference format
    // Initialize all 12 bytes to 0
    for i in 0..12 {
        block.scales[i] = 0;
    }

    // Encode subblocks 0-3
    for j in 0..4 {
        block.scales[j] = scales[j] & 0x3F; // scale low 6 bits
        block.scales[j + 4] = mins[j] & 0x3F; // min low 6 bits
    }

    // Encode subblocks 4-7
    for j in 4..8 {
        // Low 4 bits of scale and min packed into scales[j+4]
        block.scales[j + 4] = (scales[j] & 0x0F) | ((mins[j] & 0x0F) << 4);
        // High 2 bits of scale go into scales[j-4] bits [7:6]
        block.scales[j - 4] |= (scales[j] >> 4) << 6;
        // High 2 bits of min go into scales[j] bits [7:6]
        block.scales[j] |= (mins[j] >> 4) << 6;
    }

    // Fill qs (128 bytes - 4 bits per element, 2 elements per byte)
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

    // Set scale and min (f16)
    block.d =
        half::f16::to_bits(half::f16::from_f32(0.5 + (seed % 10) as f32 * 0.1));
    block.dmin =
        half::f16::to_bits(half::f16::from_f32(0.1 + (seed % 5) as f32 * 0.05));

    // Generate 8 subblocks' scales and mins (each 6-bit, 0-63)
    // Following reference's quantize_row_q5_K_ref encoding
    let mut scales = [0u8; 8];
    let mut mins = [0u8; 8];
    for i in 0..8 {
        scales[i] = next(&mut rng) % 64;
        mins[i] = next(&mut rng) % 64;
    }

    // Encode scales and mins into 12 bytes following reference format:
    // For j < 4:
    //   scales[j] = scale[j] (low 6 bits)
    //   scales[j+4] = min[j] (low 6 bits)
    // For j >= 4:
    //   scales[j+4] = (scale[j] & 0xF) | ((min[j] & 0xF) << 4)
    //   scales[j-4] |= (scale[j] >> 4) << 6
    //   scales[j] |= (min[j] >> 4) << 6

    // Initialize all 12 bytes to 0
    for i in 0..12 {
        block.scales[i] = 0;
    }

    // Encode subblocks 0-3
    for j in 0..4 {
        block.scales[j] = scales[j] & 0x3F; // scale low 6 bits
        block.scales[j + 4] = mins[j] & 0x3F; // min low 6 bits
    }

    // Encode subblocks 4-7
    for j in 4..8 {
        // Low 4 bits of scale and min packed into scales[j+4]
        block.scales[j + 4] = (scales[j] & 0x0F) | ((mins[j] & 0x0F) << 4);
        // High 2 bits of scale go into scales[j-4] bits [7:6]
        block.scales[j - 4] |= (scales[j] >> 4) << 6;
        // High 2 bits of min go into scales[j] bits [7:6]
        block.scales[j] |= (mins[j] >> 4) << 6;
    }

    // Fill qs (128 bytes - 4 bits per element)
    for i in 0..128 {
        block.qs[i] = next(&mut rng);
    }

    // Fill qh (32 bytes - 1 bit per element)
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

    // Set scale (f16)
    block.d =
        half::f16::to_bits(half::f16::from_f32(0.5 + (seed % 10) as f32 * 0.1));

    // Fill scales (16 scales per block)
    for i in 0..16 {
        block.scales[i] = (next(&mut rng) % 64) as i8;
    }

    // Fill ql (128 bytes)
    for i in 0..128 {
        block.ql[i] = next(&mut rng);
    }

    // Fill qh (64 bytes)
    for i in 0..64 {
        block.qh[i] = next(&mut rng);
    }
}

fn fill_q8_k_random(block: &mut BlockQ8_K, seed: u32) {
    let mut rng = seed;
    let next_i8 = |rng: &mut u32| {
        *rng = rng.wrapping_mul(1103515245).wrapping_add(12345);
        ((*rng >> 16) as i8) % 64
    };

    block.d = 0.3 + (seed % 5) as f32 * 0.1;

    // Fill qs (256 bytes)
    for i in 0..256 {
        block.qs[i] = next_i8(&mut rng);
    }

    // Compute bsums (sum of values in groups of 16, NOT absolute values)
    // This is required for correct Q6_K bias correction
    for g in 0..16 {
        let mut sum: i16 = 0;
        for i in 0..16 {
            sum += block.qs[g * 16 + i] as i16;
        }
        block.bsums[g] = sum;
    }
}

fn test_q5_k_interleaved_gemm() {
    println!("=== Q5_K Interleaved GEMM Test ===\n");

    // Test dimensions - start simple
    let in_features = 256; // 1 block
    let out_features = 8; // 1 group of 8 columns
    let n_tokens = 4; // 1 token group

    let nb = in_features / QK_K; // 1 block

    // Create weight matrix
    let mut weights: Vec<BlockQ5_K> = Vec::new();
    for row in 0..out_features {
        let mut block = unsafe { std::mem::zeroed() };
        fill_q5_k_random(&mut block, (row * 1000 + 42) as u32);
        weights.push(block);
    }

    // Debug: verify scales encoding/decoding for first block
    {
        let w = &weights[0];
        println!("Weight[0] scales bytes: {:?}", &w.scales);

        // Decode scales using reference's get_scale_min_k4 logic
        for j in 0..8 {
            let (sc, m) = if j < 4 {
                (w.scales[j] & 63, w.scales[j + 4] & 63)
            } else {
                let sc =
                    (w.scales[j + 4] & 0xF) | ((w.scales[j - 4] >> 6) << 4);
                let m = (w.scales[j + 4] >> 4) | ((w.scales[j] >> 6) << 4);
                (sc, m)
            };
            println!("  Subblock {}: scale={}, min={}", j, sc, m);
        }
    }

    // Create input matrix (n_tokens rows)
    let mut input: Vec<BlockQ8_K> = Vec::new();
    for token in 0..n_tokens {
        for _ in 0..nb {
            let mut block = unsafe { std::mem::zeroed() };
            fill_q8_k_random(&mut block, (token * 1000 + 123) as u32);
            input.push(block);
        }
    }

    // Compute expected results using sequential vec_dot
    let mut expected: Vec<f32> = vec![0.0; n_tokens * out_features];
    for token in 0..n_tokens {
        let token_input = &input[token * nb..(token + 1) * nb];
        for row in 0..out_features {
            let row_weights: Vec<BlockQ5_K> = vec![weights[row]];
            expected[token * out_features + row] =
                unsafe { vec_dot_q5_k_q8_k(&row_weights, token_input) };
        }
    }

    // Repack weights to interleaved format
    let interleaved_weights =
        repack_weight_q5_k(&weights, out_features, in_features);

    // Repack input to interleaved format
    let input_interleaved = repack_input_q8_k(&input, n_tokens, in_features);

    // Compute results using interleaved GEMM (parallelized)
    let mut result: Vec<f32> = vec![0.0; n_tokens * out_features];
    unsafe {
        gemm_q5_k_x8_q8_k_x4(
            &interleaved_weights,
            &input_interleaved,
            &mut result,
            out_features,
            in_features,
            n_tokens,
            1, // n_threads = 1 for deterministic testing
        );
    }

    // Verify results
    println!("Token 0 results:");
    println!("  Expected: {:?}", &expected[0..8]);
    println!("  Got:      {:?}", &result[0..8]);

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

fn test_q4_k_interleaved_gemm() {
    println!("\n=== Q4_K Interleaved GEMM Test ===\n");

    let in_features = 256;
    let out_features = 16;
    let n_tokens = 8;

    let nb = in_features / QK_K;

    // Create weight matrix
    let mut weights: Vec<BlockQ4_K> = Vec::new();
    for row in 0..out_features {
        let mut block = unsafe { std::mem::zeroed() };
        fill_q4_k_random(&mut block, (row * 1000 + 42) as u32);
        weights.push(block);
    }

    // Create input matrix
    let mut input: Vec<BlockQ8_K> = Vec::new();
    for token in 0..n_tokens {
        for _ in 0..nb {
            let mut block = unsafe { std::mem::zeroed() };
            fill_q8_k_random(&mut block, (token * 1000 + 123) as u32);
            input.push(block);
        }
    }

    // Compute expected results
    let mut expected: Vec<f32> = vec![0.0; n_tokens * out_features];
    for token in 0..n_tokens {
        let token_input = &input[token * nb..(token + 1) * nb];
        for row in 0..out_features {
            let row_weights: Vec<BlockQ4_K> = vec![weights[row]];
            expected[token * out_features + row] =
                unsafe { vec_dot_q4_k_q8_k(&row_weights, token_input) };
        }
    }

    // Repack and compute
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
            1, // n_threads = 1 for deterministic testing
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
        println!("✓ Q4_K interleaved GEMM test passed!");
    } else {
        println!("✗ Q4_K interleaved GEMM test failed!");
    }
}

fn test_q6_k_interleaved_gemm() {
    println!("\n=== Q6_K Interleaved GEMM Test ===\n");

    let in_features = 256;
    let out_features = 16;
    let n_tokens = 8;

    let nb = in_features / QK_K;

    // Create weight matrix
    let mut weights: Vec<BlockQ6_K> = Vec::new();
    for row in 0..out_features {
        let mut block = unsafe { std::mem::zeroed() };
        fill_q6_k_random(&mut block, (row * 1000 + 42) as u32);
        weights.push(block);
    }

    // Create input matrix
    let mut input: Vec<BlockQ8_K> = Vec::new();
    for token in 0..n_tokens {
        for _ in 0..nb {
            let mut block = unsafe { std::mem::zeroed() };
            fill_q8_k_random(&mut block, (token * 1000 + 123) as u32);
            input.push(block);
        }
    }

    // Compute expected results
    let mut expected: Vec<f32> = vec![0.0; n_tokens * out_features];
    for token in 0..n_tokens {
        let token_input = &input[token * nb..(token + 1) * nb];
        for row in 0..out_features {
            let row_weights: Vec<BlockQ6_K> = vec![weights[row]];
            expected[token * out_features + row] =
                unsafe { vec_dot_q6_k_q8_k(&row_weights, token_input) };
        }
    }

    // Repack and compute
    let interleaved_weights =
        repack_weight_q6_k(&weights, out_features, in_features);
    let input_interleaved = repack_input_q8_k(&input, n_tokens, in_features);

    let mut result: Vec<f32> = vec![0.0; n_tokens * out_features];
    unsafe {
        gemm_q6_k_8x4_q8_k_x4(
            &interleaved_weights,
            &input_interleaved,
            &mut result,
            out_features,
            in_features,
            n_tokens,
            1, // n_threads = 1 for deterministic testing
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
        println!("✓ Q6_K interleaved GEMM test passed!");
    } else {
        println!("✗ Q6_K interleaved GEMM test failed!");
    }
}

fn main() {
    test_q4_k_interleaved_gemm();
    test_q5_k_interleaved_gemm();
    test_q6_k_interleaved_gemm();
}

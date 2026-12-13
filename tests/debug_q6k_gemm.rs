// Debug Q6_K interleaved GEMM
use infer_train::backend::arm::interleaved_gemm::gemm_q6_k_x8_q8_k_x4;
use infer_train::backend::arm::repack::{
    repack_input_q8_k, repack_weight_q6_k,
};
use infer_train::backend::arm::vec_dot::vec_dot_q6_k_q8_k;
use infer_train::types::{BlockQ6_K, BlockQ8_K, QK_K};

fn main() {
    // First run simple test
    simple_test();

    println!("\n\n=== Original Debug Test ===\n");

    // ... rest of original code will continue
}

fn simple_test() {
    println!("=== Simple Q6_K Test ===\n");

    // Create a simple weight block where all ql = 0x11, qh = 0, scales = 1
    let weight = BlockQ6_K {
        d: half::f16::to_bits(half::f16::from_f32(1.0)),
        ql: [0x11u8; 128], // Each byte: low nibble = 1, high nibble = 1
        qh: [0u8; 64],     // All high bits are 0
        scales: [1i8; 16], // All scales are 1
    };

    // Create a simple input block where all qs = 1
    let input = BlockQ8_K {
        d: 1.0f32,
        qs: [1i8; 256],
        bsums: [16i16; 16], // Each group of 16 sums to 16
    };

    // Expected calculation:
    // For each element: q6 = -31 (since ql_nibble=1, qh_bits=0, q6_val=1, q6_signed=-31)
    // dot = -31 * 1 = -31
    // For each block (16 elements): sum = -31 * 16 = -496
    // bias = 32 * scale * bsum = 32 * 1 * 16 = 512
    // scaled_dot = -496 - 512 = -1008 per block
    // total for 16 blocks = -1008 * 16 = -16128

    let vd_result = vec_dot_q6_k_q8_k(&vec![weight], &vec![input]);
    println!("Vec_dot result: {}", vd_result);
    println!("Expected: -16128.0");

    // Manual calculation for Block 0
    println!("\n=== Manual calculation for Block 0 ===");
    let mut dot = 0i64;
    for e in 0..16 {
        let ql_byte = weight.ql[e];
        let ql_nibble = ql_byte & 0x0F;

        let qh_byte = weight.qh[e];
        let qh_bits = qh_byte & 0x03;

        let q6_val = ql_nibble | (qh_bits << 4);
        let q6_signed = (q6_val as i8).wrapping_sub(32) as i64;

        let q8_val = input.qs[e] as i64;
        dot += q6_signed * q8_val;
    }

    let scale = weight.scales[0] as i64;
    let bsum = input.bsums[0] as i64;
    let bias = 32 * scale * bsum;
    let scaled_dot = dot * scale - bias;

    println!(
        "Block 0: dot={}, scale={}, bsum={}, bias={}, scaled_dot={}",
        dot, scale, bsum, bias, scaled_dot
    );

    // Calculate total for all 16 blocks
    let mut total = 0i64;
    for sb in 0..16 {
        let half = sb / 8;
        let block_within_half = sb % 8;
        let ql_nibble_shift = if block_within_half < 4 { 0 } else { 4 };
        let qh_bits_idx = block_within_half % 2;
        let qh_bit_shift = (block_within_half / 2) * 2;
        let qh_byte_base = half * 32 + qh_bits_idx * 16;

        let mut dot = 0i64;
        for e in 0..16 {
            let ql_byte_idx = half * 64 + (block_within_half % 4) * 16 + e;
            let ql_byte = weight.ql[ql_byte_idx];
            let ql_nibble = (ql_byte >> ql_nibble_shift) & 0x0F;

            let qh_byte_idx = qh_byte_base + e;
            let qh_byte = weight.qh[qh_byte_idx];
            let qh_bits = (qh_byte >> qh_bit_shift) & 0x03;

            let q6_val = ql_nibble | (qh_bits << 4);
            let q6_signed = (q6_val as i8).wrapping_sub(32) as i64;

            let q8_val = input.qs[sb * 16 + e] as i64;
            dot += q6_signed * q8_val;
        }

        let scale = weight.scales[sb] as i64;
        let bsum = input.bsums[sb] as i64;
        let bias = 32 * scale * bsum;
        total += dot * scale - bias;
    }

    println!("\nTotal (manual): {}", total);
    println!(
        "Final (manual): {}",
        total as f32 * half::f16::from_bits(weight.d).to_f32() * input.d
    );

    // Test interleaved GEMM
    let weights = vec![weight; 8];
    let inputs = vec![input; 4];

    let interleaved_weights = repack_weight_q6_k(&weights, 8, 256);
    let input_interleaved = repack_input_q8_k(&inputs, 4, 256);

    let mut result: Vec<f32> = vec![0.0; 4 * 8];
    unsafe {
        gemm_q6_k_x8_q8_k_x4(
            &interleaved_weights,
            &input_interleaved,
            &mut result,
            8,
            256,
            4,
            1,
        );
    }

    println!("\nGEMM result for row 0: {}", result[0]);
    println!("Error: {}", (result[0] - vd_result).abs());
}

fn original_debug_test() {
    println!("\n=== Original Debug Test ===");
    let in_features = 256;
    let out_features = 8;
    let n_tokens = 4;
    let nb = in_features / QK_K;

    // Create weights with known values
    let mut weights: Vec<BlockQ6_K> = Vec::new();
    for row in 0..out_features {
        let mut block = BlockQ6_K {
            d: half::f16::to_bits(half::f16::from_f32(1.0)),
            ql: [0u8; 128],
            qh: [0u8; 64],
            scales: [1i8; 16],
        };
        // Fill with known pattern: ql = row, qh = row
        for i in 0..128 {
            block.ql[i] = ((row + i) % 16) as u8;
        }
        for i in 0..64 {
            block.qh[i] = ((row + i) % 4) as u8;
        }
        weights.push(block);
    }

    // Create input with known values
    let mut input: Vec<BlockQ8_K> = Vec::new();
    for token in 0..n_tokens {
        let mut block =
            BlockQ8_K { d: 1.0f32, qs: [0i8; 256], bsums: [0i16; 16] };
        for i in 0..256 {
            block.qs[i] = ((token + i) % 64) as i8;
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

    // Compute expected using vec_dot
    println!("Expected (vec_dot):");
    for token in 0..n_tokens {
        let token_input = &input[token * nb..(token + 1) * nb];
        for row in 0..out_features {
            let row_weights: Vec<BlockQ6_K> = vec![weights[row]];
            let result = vec_dot_q6_k_q8_k(&row_weights, token_input);
            print!("{:.2} ", result);
        }
        println!();
    }

    // Compute using interleaved GEMM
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

    println!("\nGot (interleaved GEMM):");
    for token in 0..n_tokens {
        for row in 0..out_features {
            print!("{:.2} ", result[token * out_features + row]);
        }
        println!();
    }

    // Check first element in detail
    println!("\nDetailed check for token 0, row 0:");
    let q6 = &weights[0];
    let q8 = &input[0];

    println!("q6.d = {}", half::f16::from_bits(q6.d).to_f32());
    println!("q6.ql[0..8] = {:?}", &q6.ql[0..8]);
    println!("q6.qh[0..4] = {:?}", &q6.qh[0..4]);
    println!("q6.scales[0..4] = {:?}", &q6.scales[0..4]);
    println!("q8.d = {}", q8.d);
    println!("q8.qs[0..16] = {:?}", &q8.qs[0..16]);
    println!("q8.bsums[0..4] = {:?}", &q8.bsums[0..4]);

    // Detailed trace for interleaved format
    println!("\n=== Interleaved Format Trace ===");
    let interleaved = &interleaved_weights[0];

    // For sub-blocks 0 and 4, we need ql[0..16] from original
    // In interleaved format for column 0:
    // i = 0: copy ql[0..4] -> interleaved.ql[0..4]
    // i = 8: copy ql[4..8] -> interleaved.ql[32..36]
    // i = 16: copy ql[8..12] -> interleaved.ql[64..68]
    // i = 24: copy ql[12..16] -> interleaved.ql[96..100]
    println!("Interleaved ql for column 0 (first 16 bytes of original):");
    println!("  [0..4]: {:?}", &interleaved.ql[0..4]);
    println!("  [32..36]: {:?}", &interleaved.ql[32..36]);
    println!("  [64..68]: {:?}", &interleaved.ql[64..68]);
    println!("  [96..100]: {:?}", &interleaved.ql[96..100]);

    // Manual calculation for sub-block 0
    println!("\n=== Manual Calculation for Sub-block 0 ===");
    let col = 0;
    let sb = 0;
    let half = sb / 8; // 0
    let block_within_half = sb % 8; // 0
    let ql_nibble_shift = if block_within_half < 4 { 0 } else { 4 };

    println!(
        "sb={}, half={}, block_within_half={}, ql_nibble_shift={}",
        sb, half, block_within_half, ql_nibble_shift
    );

    let mut manual_sum = 0i32;
    for e in 0..16 {
        let ql_byte_idx = half * 64 + (block_within_half % 4) * 16 + e; // 0 + 0 + e = e
        let ql_k = ql_byte_idx / 4;
        let ql_i = col + 8 * ql_k;
        let ql_dst_offset = ql_i * 4 + (ql_byte_idx % 4);
        let ql_byte = interleaved.ql[ql_dst_offset];
        let ql_nibble = (ql_byte >> ql_nibble_shift) & 0x0F;

        let qh_byte_idx = (sb * 16 + e) / 4; // e / 4
        let qh_bit_shift = (sb * 16 + e) % 4 * 2; // e % 4 * 2
        let qh_k = qh_byte_idx / 4;
        let qh_i = col + 8 * qh_k;
        let qh_dst_offset = qh_i * 4 + (qh_byte_idx % 4);
        let qh_byte = interleaved.qh[qh_dst_offset];
        let qh_bits = (qh_byte >> qh_bit_shift) & 0x03;

        let q6_val = ql_nibble | (qh_bits << 4);
        let q6_signed = (q6_val as i8).wrapping_sub(32) as i32;

        let q8_offset = sb * 64 + (e / 4) * 16 + (e % 4) + 0 * 4; // row 0
        let q8_val = input_interleaved[0].qs[q8_offset] as i32;

        manual_sum += q6_signed * q8_val;

        if e < 4 {
            println!(
                "  e={}: ql_byte_idx={}, ql_dst={}, ql_byte={}, ql_nib={}, qh_dst={}, qh_byte={}, qh_bits={}, q6={}, q8={}, q6*q8={}",
                e,
                ql_byte_idx,
                ql_dst_offset,
                ql_byte,
                ql_nibble,
                qh_dst_offset,
                qh_byte,
                qh_bits,
                q6_signed,
                q8_val,
                q6_signed * q8_val
            );
        }
    }
    println!("Manual sum for sb 0: {}", manual_sum);

    // Also calculate using vec_dot's logic
    println!("\n=== Vec_dot Logic for Sub-block 0 ===");
    let mut vec_dot_sum = 0i32;
    for e in 0..16 {
        // ql from original block
        let ql_byte = q6.ql[e]; // ql[0..15] for sb 0
        let ql_nibble = ql_byte & 0x0F; // low nibble

        // qh from original block
        let qh_byte_idx = e / 4;
        let qh_bit_shift = (e % 4) * 2;
        let qh_byte = q6.qh[qh_byte_idx];
        let qh_bits = (qh_byte >> qh_bit_shift) & 0x03;

        let q6_val = ql_nibble | (qh_bits << 4);
        let q6_signed = (q6_val as i8).wrapping_sub(32) as i32;

        // q8 from original block
        let q8_val = q8.qs[e] as i32;

        vec_dot_sum += q6_signed * q8_val;

        if e < 4 {
            println!(
                "  e={}: ql_byte={}, ql_nib={}, qh_byte_idx={}, qh_bits={}, q6={}, q8={}",
                e, ql_byte, ql_nibble, qh_byte_idx, qh_bits, q6_signed, q8_val
            );
        }
    }
    println!("Vec_dot sum for sb 0: {}", vec_dot_sum);

    // Compare interleaved q8 access with original
    println!("\n=== Q8 Access Comparison ===");
    println!("Original q8.qs[0..16]: {:?}", &q8.qs[0..16]);
    println!("Interleaved q8 layout for row 0, sb 0:");
    for e in 0..16 {
        let q8_offset = sb * 64 + (e / 4) * 16 + (e % 4) + 0 * 4; // row 0
        let q8_val = input_interleaved[0].qs[q8_offset];
        print!("{} ", q8_val);
        if e % 4 == 3 {
            print!("| ");
        }
    }
    println!();

    // Expected interleaved layout for row 0:
    // j = (e / 4) * 16 + (e % 4) + row * 4
    // e = 0: j = 0 + 0 + 0 = 0
    // e = 1: j = 0 + 1 + 0 = 1
    // e = 2: j = 0 + 2 + 0 = 2
    // e = 3: j = 0 + 3 + 0 = 3
    // e = 4: j = 16 + 0 + 0 = 16
    // ...
    // This should give us q8[0], q8[1], q8[2], q8[3], q8[16], q8[17], ...
    // But we want q8[0], q8[1], q8[2], q8[3], q8[4], q8[5], ...
    // So the formula is wrong!

    // Wait, looking at the output, the interleaved layout is:
    // 0 1 2 3 | 4 5 6 7 | 8 9 10 11 | 12 13 14 15
    // which IS the correct q8[0..16] for sub-block 0!
    // So the q8 access is correct!

    // Let me check all sub-blocks
    println!("\n=== All Sub-blocks Calculation ===");
    let mut total_manual = 0i32;
    let mut total_vec_dot = 0i32;

    for sb in 0..16 {
        let half = sb / 8;
        let block_within_half = sb % 8;
        let ql_nibble_shift = if block_within_half < 4 { 0 } else { 4 };

        let mut sb_manual = 0i32;
        let mut sb_vec_dot = 0i32;

        for e in 0..16 {
            // Manual calculation (interleaved format)
            let ql_byte_idx = half * 64 + (block_within_half % 4) * 16 + e;
            let ql_k = ql_byte_idx / 4;
            let ql_i = col + 8 * ql_k;
            let ql_dst_offset = ql_i * 4 + (ql_byte_idx % 4);
            let ql_byte = interleaved.ql[ql_dst_offset];
            let ql_nibble = (ql_byte >> ql_nibble_shift) & 0x0F;

            let qh_byte_idx = (sb * 16 + e) / 4;
            let qh_bit_shift = (sb * 16 + e) % 4 * 2;
            let qh_k = qh_byte_idx / 4;
            let qh_i = col + 8 * qh_k;
            let qh_dst_offset = qh_i * 4 + (qh_byte_idx % 4);
            let qh_byte = interleaved.qh[qh_dst_offset];
            let qh_bits = (qh_byte >> qh_bit_shift) & 0x03;

            let q6_val = ql_nibble | (qh_bits << 4);
            let q6_signed = (q6_val as i8).wrapping_sub(32) as i32;

            let q8_offset = sb * 64 + (e / 4) * 16 + (e % 4) + 0 * 4;
            let q8_val = input_interleaved[0].qs[q8_offset] as i32;

            sb_manual += q6_signed * q8_val;

            // Vec_dot calculation (original format)
            let ql_byte_orig = q6.ql[ql_byte_idx];
            let ql_nibble_orig = if block_within_half < 4 {
                ql_byte_orig & 0x0F
            } else {
                (ql_byte_orig >> 4) & 0x0F
            };

            let qh_byte_orig = q6.qh[qh_byte_idx];
            let qh_bits_orig = (qh_byte_orig >> qh_bit_shift) & 0x03;

            let q6_val_orig = ql_nibble_orig | (qh_bits_orig << 4);
            let q6_signed_orig = (q6_val_orig as i8).wrapping_sub(32) as i32;

            let q8_val_orig = q8.qs[sb * 16 + e] as i32;

            sb_vec_dot += q6_signed_orig * q8_val_orig;
        }

        // Get the scale for this sub-block
        let scale = interleaved.scales[sb * 8 + col] as i32;

        // Bias correction
        let bsum = q8.bsums[sb] as i32;
        let bias_manual = 32 * scale * bsum;
        let bias_vec_dot = 32 * scale * bsum;

        let dot_manual = sb_manual * scale - bias_manual;
        let dot_vec_dot = sb_vec_dot * scale - bias_vec_dot;

        println!(
            "sb={}: manual_sum={}, vec_dot_sum={}, scale={}, bsum={}, dot_manual={}, dot_vec_dot={}",
            sb, sb_manual, sb_vec_dot, scale, bsum, dot_manual, dot_vec_dot
        );

        total_manual += dot_manual;
        total_vec_dot += dot_vec_dot;
    }

    println!("\nTotal manual: {}", total_manual);
    println!("Total vec_dot: {}", total_vec_dot);
    println!(
        "d_q6 * d_q8 = {} * {} = {}",
        q6.d,
        q8.d,
        half::f16::from_bits(q6.d).to_f32() * q8.d
    );
    println!(
        "Final manual: {}",
        total_manual as f32 * half::f16::from_bits(q6.d).to_f32() * q8.d
    );
    println!(
        "Final vec_dot: {}",
        total_vec_dot as f32 * half::f16::from_bits(q6.d).to_f32() * q8.d
    );

    // Check actual vec_dot result
    let actual_vec_dot = vec_dot_q6_k_q8_k(&vec![*q6], &vec![*q8]);
    println!("\nActual vec_dot result: {}", actual_vec_dot);

    // Also check with test_interleaved_gemm data
    println!("\n=== Using test_interleaved_gemm data pattern ===");
    let mut test_weights: Vec<BlockQ6_K> = Vec::new();
    for row in 0..16 {
        let mut block = unsafe { std::mem::zeroed() };
        fill_q6_k_random(&mut block, (row * 1000 + 42) as u32);
        test_weights.push(block);
    }

    let mut test_input: Vec<BlockQ8_K> = Vec::new();
    for token in 0..8 {
        for _ in 0..1 {
            let mut block = unsafe { std::mem::zeroed() };
            fill_q8_k_random(&mut block, (token * 1000 + 123) as u32);
            test_input.push(block);
        }
    }

    let test_expected =
        vec_dot_q6_k_q8_k(&test_weights[0..1], &test_input[0..1]);
    let test_interleaved_w = repack_weight_q6_k(&test_weights, 16, 256);
    let test_interleaved_i = repack_input_q8_k(&test_input, 8, 256);

    let mut test_result: Vec<f32> = vec![0.0; 8 * 16];
    unsafe {
        gemm_q6_k_x8_q8_k_x4(
            &test_interleaved_w,
            &test_interleaved_i,
            &mut test_result,
            16,
            256,
            8,
            1,
        );
    }

    println!("Expected (vec_dot for row 0, token 0): {}", test_expected);
    println!("Got (GEMM for row 0, token 0): {}", test_result[0]);

    // Debug: Check the test weights and input
    println!("\nTest weights[0]:");
    println!("  d = {}", half::f16::from_bits(test_weights[0].d).to_f32());
    println!("  scales[0..4] = {:?}", &test_weights[0].scales[0..4]);
    println!("  ql[0..16] = {:?}", &test_weights[0].ql[0..16]);
    println!("  qh[0..8] = {:?}", &test_weights[0].qh[0..8]);

    println!("\nTest input[0]:");
    println!("  d = {}", test_input[0].d);
    println!("  qs[0..16] = {:?}", &test_input[0].qs[0..16]);
    println!("  bsums[0..4] = {:?}", &test_input[0].bsums[0..4]);

    // Manual trace for test_interleaved_gemm data
    println!("\n=== Manual trace for test weights ===");
    let tw = &test_weights[0];
    let ti = &test_input[0];

    let d_q6 = half::f16::from_bits(tw.d).to_f32();
    let d_q8 = ti.d;
    println!("d_q6 = {}, d_q8 = {}, d = {}", d_q6, d_q8, d_q6 * d_q8);

    // Process each sub-block
    let mut total_dot = 0i64;
    for sb in 0..16 {
        let half = sb / 8;
        let block_within_half = sb % 8;

        let ql_nibble_shift = if block_within_half < 4 { 0 } else { 4 };

        // qh layout from vec_dot:
        // Block 0,1: bits 0-1 of qh_bits.0,1
        // Block 2,3: bits 2-3 of qh_bits.0,1
        // Block 4,5: bits 4-5 of qh_bits.0,1
        // Block 6,7: bits 6-7 of qh_bits.0,1
        // So: bit_shift = (block_within_half / 2) * 2
        // And: qh_bits_idx = block_within_half % 2
        let qh_bits_idx = block_within_half % 2; // 0 or 1
        let qh_bit_shift = (block_within_half / 2) * 2; // 0, 2, 4, or 6

        // qh_byte_idx = half * 32 + qh_bits_idx * 16 + e
        let qh_byte_base = half * 32 + qh_bits_idx * 16;

        let mut dot = 0i64;
        for e in 0..16 {
            // ql access
            let ql_byte_idx = half * 64 + (block_within_half % 4) * 16 + e;
            let ql_byte = tw.ql[ql_byte_idx];
            let ql_nibble = (ql_byte >> ql_nibble_shift) & 0x0F;

            // qh access
            let qh_byte_idx = qh_byte_base + e;
            let qh_byte = tw.qh[qh_byte_idx];
            let qh_bits = (qh_byte >> qh_bit_shift) & 0x03;

            let q6_val = ql_nibble | (qh_bits << 4);
            let q6_signed = (q6_val as i8).wrapping_sub(32) as i64;

            let q8_val = ti.qs[sb * 16 + e] as i64;
            dot += q6_signed * q8_val;
        }

        let scale = tw.scales[sb] as i64;
        let bsum = ti.bsums[sb] as i64;
        let bias = 32 * scale * bsum;
        let scaled_dot = dot * scale - bias;
        total_dot += scaled_dot;

        if sb < 4 {
            println!(
                "sb={}: dot={}, scale={}, bsum={}, bias={}, scaled_dot={}",
                sb, dot, scale, bsum, bias, scaled_dot
            );
        }
    }

    println!("\nTotal dot (manual): {}", total_dot);
    println!(
        "Final result (manual): {} * {} = {}",
        d_q6 * d_q8,
        total_dot,
        d_q6 * d_q8 * total_dot as f32
    );

    // Detailed trace for block 0
    println!("\n=== Detailed trace for block 0 ===");
    let sb = 0;
    let half = sb / 8;
    let block_within_half = sb % 8;
    let ql_nibble_shift = if block_within_half < 4 { 0 } else { 4 };
    let qh_bits_idx = block_within_half % 2;
    let qh_bit_shift = (block_within_half / 2) * 2;
    let qh_byte_base = half * 32 + qh_bits_idx * 16;

    let mut block_dot = 0i64;
    for e in 0..16 {
        let ql_byte_idx = half * 64 + (block_within_half % 4) * 16 + e;
        let ql_byte = tw.ql[ql_byte_idx];
        let ql_nibble = (ql_byte >> ql_nibble_shift) & 0x0F;

        let qh_byte_idx = qh_byte_base + e;
        let qh_byte = tw.qh[qh_byte_idx];
        let qh_bits = (qh_byte >> qh_bit_shift) & 0x03;

        let q6_val = ql_nibble | (qh_bits << 4);
        let q6_signed = (q6_val as i8).wrapping_sub(32) as i64;

        let q8_val = ti.qs[sb * 16 + e] as i64;
        let contribution = q6_signed * q8_val;
        block_dot += contribution;

        if e < 4 {
            println!(
                "  e={}: ql[{}]={:08b}, nibble_shift={}, ql_nib={}, qh[{}]={:08b}, qh_shift={}, qh_bits={}, q6={}, q8={}, contrib={}",
                e,
                ql_byte_idx,
                ql_byte,
                ql_nibble_shift,
                ql_nibble,
                qh_byte_idx,
                qh_byte,
                qh_bit_shift,
                qh_bits,
                q6_signed,
                q8_val,
                contribution
            );
        }
    }
    println!("Block 0 dot = {}", block_dot);
    println!("Scale = {}", tw.scales[0]);
    println!("Bsum = {}", ti.bsums[0]);
    println!(
        "Bias = 32 * {} * {} = {}",
        tw.scales[0],
        ti.bsums[0],
        32 * tw.scales[0] as i64 * ti.bsums[0] as i64
    );
    println!(
        "Scaled dot = {} * {} - bias = {}",
        block_dot,
        tw.scales[0],
        block_dot * tw.scales[0] as i64
            - 32 * tw.scales[0] as i64 * ti.bsums[0] as i64
    );

    let vd_result =
        vec_dot_q6_k_q8_k(&vec![test_weights[0]], &vec![test_input[0]]);
    println!(
        "\nVec_dot result for test_weights[0] x test_input[0]: {}",
        vd_result
    );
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

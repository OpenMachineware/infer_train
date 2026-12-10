// Test Q4_0 GEMV with controlled values

use infer_train::backend::arm::interleaved_gemv::gemv_q4_0_8x8_q8_0;
use infer_train::backend::arm::repack::repack_weight_q4_0_x8;
use infer_train::types::{BlockQ4_0, BlockQ8_0, fp32_to_fp16};

fn main() {
    println!("Test 1: Single block, all same values");
    test_single_block();

    println!("\nTest 2: Multiple blocks, all same values");
    test_multiple_blocks();

    println!("\nTest 3: Different values per column");
    test_different_columns();
}

fn test_single_block() {
    let n = 32;
    let nc = 8;

    // Weights: column 0 has value 1.0, others have value 1.0
    // Scale: 1/7 for all (max Q4 value = 7)
    let mut weights_q4_0: Vec<BlockQ4_0> = Vec::new();
    for col in 0..nc {
        let mut block = BlockQ4_0 { d: 0, qs: [0u8; 16] };
        block.d = fp32_to_fp16(1.0 / 7.0);
        // All values = 7 (unsigned 15 -> signed 7)
        for j in 0..16 {
            block.qs[j] = 0xFF; // 15 in both nibbles
        }
        weights_q4_0.push(block);
    }

    let weights_interleaved = repack_weight_q4_0_x8(&weights_q4_0, nc, n);

    // Input: all 1.0
    let mut inputs_q8_0: Vec<BlockQ8_0> = Vec::new();
    let mut block = BlockQ8_0 { d: 0, qs: [0i8; 32] };
    block.d = fp32_to_fp16(1.0 / 127.0);
    for i in 0..32 {
        block.qs[i] = 127;
    }
    inputs_q8_0.push(block);

    let mut output: Vec<f32> = vec![0.0; nc];
    unsafe {
        gemv_q4_0_8x8_q8_0(
            &weights_interleaved,
            &inputs_q8_0,
            &mut output,
            nc,
            n,
        );
    }

    // Expected: 32 * (7 * 1/7) * (127 * 1/127) = 32 * 1.0 * 1.0 = 32.0
    println!("  Expected: 32.0 for all columns");
    println!("  Got: {:.2} each", output[0]);
    let max_error =
        output.iter().map(|v| (32.0 - v).abs()).fold(0.0_f32, f32::max);
    println!("  Max error: {:.6}", max_error);
}

fn test_multiple_blocks() {
    let n = 64; // 2 blocks
    let nc = 8;

    // Weights: all 1.0
    let mut weights_q4_0: Vec<BlockQ4_0> = Vec::new();
    for col in 0..nc {
        for _block in 0..2 {
            let mut block = BlockQ4_0 { d: 0, qs: [0u8; 16] };
            block.d = fp32_to_fp16(1.0 / 7.0);
            for j in 0..16 {
                block.qs[j] = 0xFF;
            }
            weights_q4_0.push(block);
        }
    }

    let weights_interleaved = repack_weight_q4_0_x8(&weights_q4_0, nc, n);

    // Input: all 1.0
    let mut inputs_q8_0: Vec<BlockQ8_0> = Vec::new();
    for _block in 0..2 {
        let mut block = BlockQ8_0 { d: 0, qs: [0i8; 32] };
        block.d = fp32_to_fp16(1.0 / 127.0);
        for i in 0..32 {
            block.qs[i] = 127;
        }
        inputs_q8_0.push(block);
    }

    let mut output: Vec<f32> = vec![0.0; nc];
    unsafe {
        gemv_q4_0_8x8_q8_0(
            &weights_interleaved,
            &inputs_q8_0,
            &mut output,
            nc,
            n,
        );
    }

    // Expected: 64 * 1.0 * 1.0 = 64.0
    println!("  Expected: 64.0 for all columns");
    println!("  Got: {:.2} each", output[0]);
    let max_error =
        output.iter().map(|v| (64.0 - v).abs()).fold(0.0_f32, f32::max);
    println!("  Max error: {:.6}", max_error);
}

fn test_different_columns() {
    let n = 32;
    let nc = 8;

    // Different values per column
    let mut weights_q4_0: Vec<BlockQ4_0> = Vec::new();
    for col in 0..nc {
        let val = (col + 1) as f32; // 1.0, 2.0, 3.0, ...
        let mut block = BlockQ4_0 { d: 0, qs: [0u8; 16] };
        block.d = fp32_to_fp16(val / 7.0);
        // All values = 7 (signed)
        for j in 0..16 {
            block.qs[j] = 0xFF;
        }
        weights_q4_0.push(block);
    }

    let weights_interleaved = repack_weight_q4_0_x8(&weights_q4_0, nc, n);

    // Input: all 1.0
    let mut inputs_q8_0: Vec<BlockQ8_0> = Vec::new();
    let mut block = BlockQ8_0 { d: 0, qs: [0i8; 32] };
    block.d = fp32_to_fp16(1.0 / 127.0);
    for i in 0..32 {
        block.qs[i] = 127;
    }
    inputs_q8_0.push(block);

    let mut output: Vec<f32> = vec![0.0; nc];
    unsafe {
        gemv_q4_0_8x8_q8_0(
            &weights_interleaved,
            &inputs_q8_0,
            &mut output,
            nc,
            n,
        );
    }

    // Expected: 32 * col_val * 1.0
    println!("  Expected: 32.0, 64.0, 96.0, ...");
    println!(
        "  Got: {:.2}, {:.2}, {:.2}, {:.2}, {:.2}, {:.2}, {:.2}, {:.2}",
        output[0],
        output[1],
        output[2],
        output[3],
        output[4],
        output[5],
        output[6],
        output[7]
    );

    let expected: Vec<f32> = (1..=8).map(|c| 32.0 * c as f32).collect();
    let mut max_rel_error = 0.0_f32;
    for col in 0..nc {
        let rel_error = (expected[col] - output[col]).abs() / expected[col];
        max_rel_error = max_rel_error.max(rel_error);
    }
    println!("  Max relative error: {:.2}%", max_rel_error * 100.0);
}

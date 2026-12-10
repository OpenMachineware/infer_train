// Test Q4_0 8x8 interleaved GEMM correctness

use infer_train::backend::arm::interleaved_gemm::gemm_q4_0_8x8_q8_0;
use infer_train::backend::arm::repack::{
    repack_q4_0_to_x8, repack_q8_0_to_x4_blocklen8,
};
use infer_train::types::{
    BlockQ4_0, BlockQ4_0x8, BlockQ8_0, BlockQ8_0x4, fp32_to_fp16,
};

fn main() {
    println!("Q4_0 8x8 interleaved GEMM test");
    println!("================================");

    // Simple test with all 1s
    println!("\nSimple test (all 1s):");
    test_simple();

    // Random test
    println!("\nRandom test:");
    test_random();
}

fn test_simple() {
    let n = 32;
    let nc = 8; // 8 columns for 8x8
    let nr = 4; // 4 tokens

    // Quantize weights to Q4_0 (all 1s)
    // Q4_0 format: byte j has element j in low nibble, element j+16 in high nibble
    // To get all 1s, we need both nibbles to be 8 (value 0 after subtracting 8)
    // So byte = 0x88, then XOR 0x88 gives 0x00 which represents value 0
    // Actually, to get value 1, we need value = 9 before XOR, so byte = 0x99
    let mut weights_q4_0: Vec<BlockQ4_0> = Vec::new();
    for _ in 0..nc {
        let mut block = BlockQ4_0 { d: 0, qs: [0u8; 16] };
        block.d = fp32_to_fp16(1.0 / 7.0); // Scale to fit 4-bit range
        for i in 0..16 {
            // All values are 7 (max positive), encoded as 0xF (15 unsigned, 7 signed after XOR)
            block.qs[i] = 0xFF; // 0xF | (0xF << 4) = 0xFF
        }
        weights_q4_0.push(block);
    }

    // Repack to interleaved format (8 columns at a time)
    let mut weights_interleaved: Vec<BlockQ4_0x8> = Vec::new();
    for col_group in 0..nc / 8 {
        let mut input_blocks: [BlockQ4_0; 8] = unsafe { std::mem::zeroed() };
        for i in 0..8 {
            input_blocks[i] = weights_q4_0[col_group * 8 + i];
        }
        weights_interleaved.push(repack_q4_0_to_x8(&input_blocks));
    }

    // Quantize inputs (all 1s)
    let mut inputs_q8_0: Vec<BlockQ8_0> = Vec::new();
    for _ in 0..nr {
        let mut block = BlockQ8_0 { d: 0, qs: [0i8; 32] };
        block.d = fp32_to_fp16(1.0 / 127.0); // Scale to fit 8-bit range
        for i in 0..32 {
            block.qs[i] = 127; // All 127s
        }
        inputs_q8_0.push(block);
    }

    // Repack to interleaved format (4 tokens at a time)
    let mut inputs_interleaved: Vec<BlockQ8_0x4> = Vec::new();
    for tok_group in 0..nr / 4 {
        let mut input_blocks: [BlockQ8_0; 4] = unsafe { std::mem::zeroed() };
        for i in 0..4 {
            input_blocks[i] = inputs_q8_0[tok_group * 4 + i];
        }
        inputs_interleaved.push(repack_q8_0_to_x4_blocklen8(&input_blocks));
    }

    // Reference: 32 ones * 1.0 = 32.0
    let output_ref: f32 = 32.0;

    // GEMM
    let mut output_gemm: Vec<f32> = vec![0.0; nr * nc];
    unsafe {
        gemm_q4_0_8x8_q8_0(
            &weights_interleaved,
            &inputs_interleaved,
            &mut output_gemm,
            nc,
            n,
            nr,
            1,
        );
    }

    println!("  Expected: {:.2}", output_ref);
    println!("  Got: {:.2}", output_gemm[0]);
    println!("  Error: {:.4}", (output_ref - output_gemm[0]).abs());
    println!(
        "  Relative error: {:.2}%",
        (output_ref - output_gemm[0]).abs() / output_ref * 100.0
    );
}

fn test_random() {
    use rand::Rng;

    let n = 256;
    let nc = 16; // 16 columns (2 groups of 8)
    let nr = 8; // 8 tokens (2 groups of 4)
    let nb = n / 32;

    let mut rng = rand::thread_rng();
    let weights_f32: Vec<f32> =
        (0..nc * n).map(|_| rng.gen_range(-2.0..2.0)).collect();
    let inputs_f32: Vec<f32> =
        (0..nr * n).map(|_| rng.gen_range(-1.0..1.0)).collect();

    // Quantize weights to Q4_0 (following reference's quantize_row_q4_0_ref)
    // Q4_0 format: byte j has element j in low nibble, element j+16 in high nibble
    let mut weights_q4_0: Vec<BlockQ4_0> = Vec::with_capacity(nc * nb);
    for row in 0..nc {
        for b in 0..nb {
            let mut block = BlockQ4_0 { d: 0, qs: [0u8; 16] };
            let start = row * n + b * 32;
            let max_abs = weights_f32[start..start + 32]
                .iter()
                .map(|x| x.abs())
                .fold(0.0_f32, f32::max);
            let scale = if max_abs > 0.0 { max_abs / 7.0 } else { 1.0 };
            block.d = fp32_to_fp16(scale);
            let inv_scale = 1.0 / scale;
            for j in 0..16 {
                // Byte j: low nibble = element j, high nibble = element j+16
                let v0 =
                    (weights_f32[start + j] * inv_scale).round() as i32 + 8;
                let v1 = (weights_f32[start + 16 + j] * inv_scale).round()
                    as i32
                    + 8;
                block.qs[j] =
                    v0.clamp(0, 15) as u8 | ((v1.clamp(0, 15) as u8) << 4);
            }
            weights_q4_0.push(block);
        }
    }

    // Repack weights to Q4_0x8
    let mut weights_interleaved: Vec<BlockQ4_0x8> = Vec::new();
    for col_group in 0..nc / 8 {
        for b in 0..nb {
            let mut input_blocks: [BlockQ4_0; 8] =
                unsafe { std::mem::zeroed() };
            for i in 0..8 {
                let row_idx = col_group * 8 + i;
                input_blocks[i] = weights_q4_0[row_idx * nb + b];
            }
            weights_interleaved.push(repack_q4_0_to_x8(&input_blocks));
        }
    }

    // Quantize inputs to Q8_0
    let mut inputs_q8_0: Vec<BlockQ8_0> = Vec::with_capacity(nr * nb);
    for tok in 0..nr {
        for b in 0..nb {
            let mut block = BlockQ8_0 { d: 0, qs: [0i8; 32] };
            let start = tok * n + b * 32;
            let max_abs = inputs_f32[start..start + 32]
                .iter()
                .map(|x| x.abs())
                .fold(0.0_f32, f32::max);
            let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
            block.d = fp32_to_fp16(scale);
            let inv_scale = 1.0 / scale;
            for i in 0..32 {
                block.qs[i] = (inputs_f32[start + i] * inv_scale)
                    .round()
                    .clamp(-127.0, 127.0) as i8;
            }
            inputs_q8_0.push(block);
        }
    }

    // Repack inputs to Q8_0x4
    let mut inputs_interleaved: Vec<BlockQ8_0x4> = Vec::new();
    for tok_group in 0..nr / 4 {
        for b in 0..nb {
            let mut input_blocks: [BlockQ8_0; 4] =
                unsafe { std::mem::zeroed() };
            for i in 0..4 {
                let tok_idx = tok_group * 4 + i;
                input_blocks[i] = inputs_q8_0[tok_idx * nb + b];
            }
            inputs_interleaved.push(repack_q8_0_to_x4_blocklen8(&input_blocks));
        }
    }

    // Reference computation
    let mut output_ref: Vec<f32> = vec![0.0; nr * nc];
    for tok in 0..nr {
        for col in 0..nc {
            for k in 0..n {
                output_ref[tok * nc + col] +=
                    weights_f32[col * n + k] * inputs_f32[tok * n + k];
            }
        }
    }

    // GEMM computation
    let mut output_gemm: Vec<f32> = vec![0.0; nr * nc];
    unsafe {
        gemm_q4_0_8x8_q8_0(
            &weights_interleaved,
            &inputs_interleaved,
            &mut output_gemm,
            nc,
            n,
            nr,
            1,
        );
    }

    // Compare results
    let mut max_error = 0.0_f32;
    let mut total_rel_error = 0.0_f32;
    let mut count = 0;

    for tok in 0..nr {
        for col in 0..nc {
            let error = (output_ref[tok * nc + col]
                - output_gemm[tok * nc + col])
                .abs();
            max_error = max_error.max(error);
            if output_ref[tok * nc + col].abs() > 1.0 {
                total_rel_error += error / output_ref[tok * nc + col].abs();
                count += 1;
            }
        }
    }

    println!("  Max absolute error: {:.6}", max_error);
    println!(
        "  Average relative error: {:.2}%",
        total_rel_error / count as f32 * 100.0
    );

    if (total_rel_error / count as f32) < 0.15 {
        println!("  PASSED!");
    } else {
        println!("  FAILED!");
        std::process::exit(1);
    }
}

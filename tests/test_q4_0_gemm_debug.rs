// Test Q4_0 interleaved GEMM correctness - Debug version

use infer_train::backend::arm::interleaved_gemm::gemm_q4_0_4x4_q8_0;
use infer_train::backend::arm::repack::{
    repack_input_q8_0, repack_weight_q4_0,
};
use infer_train::types::{BlockQ4_0, BlockQ8_0, fp16_to_fp32, fp32_to_fp16};

fn main() {
    println!("Testing Q4_0 4x4 interleaved GEMM - Debug...");

    // Minimal test: 1 block only
    let n = 32; // in_features (exactly 1 block)
    let nc = 4; // out_features (1 group)
    let nr = 4; // tokens (1 group)

    // Use fixed values for easier debugging
    // Weight: all 1s
    let weights_f32: Vec<f32> = vec![1.0; nc * n];
    // Input: all 1s
    let inputs_f32: Vec<f32> = vec![1.0; nr * n];

    // Quantize weights
    let mut weights_q4_0: Vec<BlockQ4_0> = Vec::new();
    for row in 0..nc {
        let mut block = BlockQ4_0 { d: 0, qs: [0u8; 16] };
        block.d = fp32_to_fp16(1.0 / 7.0); // scale for value 1.0

        for i in 0..16 {
            // v = 1, v*7 = 7, +8 = 15, so qs[i] = 0xFF (both nibbles = 15)
            block.qs[i] = 0xFF; // low nibble = 15, high nibble = 15
        }
        weights_q4_0.push(block);
    }

    println!("Weights Q4_0:");
    for (i, b) in weights_q4_0.iter().enumerate() {
        println!(
            "  Block {}: scale={:.6}, qs[0]={:02X}",
            i,
            fp16_to_fp32(b.d),
            b.qs[0]
        );
    }

    let weights_interleaved = repack_weight_q4_0(&weights_q4_0, nc, n);
    println!("\nWeights interleaved:");
    println!(
        "  scales = {:?}",
        weights_interleaved[0]
            .d
            .iter()
            .map(|&s| fp16_to_fp32(s))
            .collect::<Vec<_>>()
    );
    println!("  qs[0..4] = {:02X?}", &weights_interleaved[0].qs[0..4]);

    // Quantize inputs
    let mut inputs_q8_0: Vec<BlockQ8_0> = Vec::new();
    for tok in 0..nr {
        let mut block = BlockQ8_0 { d: 0, qs: [0i8; 32] };
        block.d = fp32_to_fp16(1.0 / 127.0); // scale for value 1.0
        for i in 0..32 {
            block.qs[i] = 127; // quantized value for 1.0
        }
        inputs_q8_0.push(block);
    }

    println!("\nInputs Q8_0:");
    for (i, b) in inputs_q8_0.iter().enumerate() {
        println!(
            "  Block {}: scale={:.6}, qs[0]={}",
            i,
            fp16_to_fp32(b.d),
            b.qs[0]
        );
    }

    let inputs_interleaved = repack_input_q8_0(&inputs_q8_0, nr, n);
    println!("\nInputs interleaved:");
    println!(
        "  scales = {:?}",
        inputs_interleaved[0]
            .d
            .iter()
            .map(|&s| fp16_to_fp32(s))
            .collect::<Vec<_>>()
    );
    println!("  qs[0..8] = {:?}", &inputs_interleaved[0].qs[0..8]);

    // Compute reference output
    let mut output_ref: Vec<f32> = vec![0.0; nr * nc];
    for tok in 0..nr {
        for col in 0..nc {
            let mut sum = 0.0_f32;
            for k in 0..n {
                sum += weights_f32[col * n + k] * inputs_f32[tok * n + k];
            }
            output_ref[tok * nc + col] = sum;
        }
    }

    println!(
        "\nExpected output (f32 reference): {} for each element",
        output_ref[0]
    );

    // Compute using interleaved GEMM
    let mut output_gemm: Vec<f32> = vec![0.0; nr * nc];
    unsafe {
        gemm_q4_0_4x4_q8_0(
            &weights_interleaved,
            &inputs_interleaved,
            &mut output_gemm,
            nc,
            n,
            nr,
            1,
        );
    }

    println!("\nGEMM output:");
    for tok in 0..nr {
        println!(
            "  Token {}: {:?}",
            tok,
            &output_gemm[tok * nc..tok * nc + nc]
        );
    }

    // Manual trace of the calculation
    println!("\n--- Manual calculation trace ---");

    // Q4_0 after XOR 0x88:
    // Original: 0xFF (low nibble = 15, high nibble = 15)
    // After XOR: 0x77 (low nibble = 7, high nibble = 7)
    //
    // The nibbles now represent signed values directly: 7 and 7

    // GEMM code does:
    // v0 = ((q4_byte & 0x0F) << 4) as i8 as i32
    // v1 = (q4_byte & 0xF0) as i8 as i32
    //
    // For q4_byte = 0x77:
    // v0 = ((7) << 4) as i8 = 112
    // v1 = (0x70) as i8 = 112
    //
    // This is WRONG! The values should be 7 and 7.

    println!("Q4 decoding for byte 0xFF (after XOR 0x88 = 0x77):");
    let q4_byte: u8 = 0x77;
    let v0 = ((q4_byte & 0x0F) << 4) as i8 as i32;
    let v1 = (q4_byte & 0xF0) as i8 as i32;
    println!("  Current code: v0={}, v1={}", v0, v1);
    println!("  Expected: v0=7, v1=7 (the signed nibble values)");

    // Correct decoding should be:
    // v0 = (q4_byte & 0x0F) as i8  // low nibble as signed (but it's only 4 bits!)
    // Actually, we need to sign-extend the 4-bit value to 8-bit
    // For signed 4-bit value, the range is -8 to 7
    // To get the signed 4-bit value, we need to interpret the nibble as signed
    let nibble = q4_byte & 0x0F;
    let v0_correct =
        if nibble >= 8 { (nibble as i8) - 16 } else { nibble as i8 };
    println!("  Correct low nibble decoding: {}", v0_correct);

    // But wait, XOR 0x88 already converts unsigned to signed!
    // 15 XOR 8 = 7 (unsigned)
    // But 0 XOR 8 = 8 (unsigned), which we want to be -8
    //
    // Let me think about this differently:
    // Unsigned value u in [0, 15] -> Signed value s in [-8, 7]
    // s = u - 8 (mod 16)
    //
    // XOR 0x88 on a nibble: u XOR 8
    // If u = 15, u XOR 8 = 7 (which is 15 - 8 = 7 ✓)
    // If u = 0, u XOR 8 = 8 (but we want -8)
    //
    // Hmm, XOR 0x8 doesn't give us the signed value directly.
    // It gives us: u XOR 8 = (u - 8) mod 16 (considering wrap-around)
    // For u = 0: 0 XOR 8 = 8, which is -8 + 16 = 8 (mod 16)
    // So 8 in the nibble represents -8 (if we interpret it as signed 4-bit)

    // Actually, for 4-bit values, the signed interpretation is:
    // 0-7: positive values 0-7
    // 8-15: negative values -8 to -1
    //
    // So after XOR 0x8:
    // u = 0 -> 8, which is -8 in signed 4-bit ✓
    // u = 15 -> 7, which is 7 in signed 4-bit ✓

    // But the GEMM code does:
    // v0 = ((nibble) << 4) as i8
    // This gives us the nibble * 16, not the nibble itself!

    // The fix should be:
    // v0 = nibble as i8  (but this doesn't sign-extend properly for values 8-15)
    //
    // For proper sign extension of 4-bit to 8-bit:
    // If nibble >= 8, it's negative, so subtract 16
    // v0 = if nibble >= 8 { nibble as i8 - 16 } else { nibble as i8 }
    //
    // Or use the fact that XOR 0x8 already gives us the correct unsigned value,
    // and we just need to sign-extend it:
    // v0 = ((nibble as i8) << 4) >> 4  // sign extend from bit 3

    let nibble = 8u8; // should represent -8
    let v = ((nibble as i8) << 4) >> 4; // sign extend
    println!("\nSign extension test: nibble 8 -> {} (should be -8)", v);

    let nibble = 7u8; // should represent 7
    let v = ((nibble as i8) << 4) >> 4; // sign extend
    println!("Sign extension test: nibble 7 -> {} (should be 7)", v);
}

// Debug Q4_0 GEMV to trace through values

use infer_train::backend::arm::repack::repack_weight_q4_0_x8;
use infer_train::types::{BlockQ4_0, BlockQ8_0, fp32_to_fp16};

fn main() {
    // Test with known values
    let n = 32;
    let nc = 8;

    // Create simple weights: column 0 has value 1.0, others have value 2.0
    let mut weights_q4_0: Vec<BlockQ4_0> = Vec::new();
    for col in 0..nc {
        let val = if col == 0 { 1.0f32 } else { 2.0f32 };
        let mut block = BlockQ4_0 { d: 0, qs: [0u8; 16] };

        // Scale: max value / 7
        let scale = val.abs() / 7.0;
        block.d = fp32_to_fp16(scale);

        // Quantized value: val / scale + 8 = val * 7 / val.abs() + 8
        // For val=1.0: q = 7 + 8 = 15
        // For val=2.0: q = 14 + 8 = 14? No wait, 2 / (2/7) = 7, so q = 7 + 8 = 15
        // Actually scale = 2/7 for val=2, so q = 2 / (2/7) = 7, plus 8 = 15
        // Both should give 15 (max positive)
        let q_val = ((val / scale).round() as i32 + 8).clamp(0, 15) as u8;
        println!(
            "Column {}: val={}, scale={}, q_val={}",
            col, val, scale, q_val
        );

        // All 32 elements have the same value
        for j in 0..16 {
            block.qs[j] = q_val | (q_val << 4);
        }
        weights_q4_0.push(block);
    }

    // Check the packed weights
    println!("\nBefore repack:");
    for (i, block) in weights_q4_0.iter().enumerate().take(4) {
        println!("  Block {}: d={}, qs[0]={:02X}", i, block.d, block.qs[0]);
    }

    let weights_interleaved = repack_weight_q4_0_x8(&weights_q4_0, nc, n);

    println!("\nAfter repack (first block):");
    println!("  d: {:?}", weights_interleaved[0].d);
    println!("  qs[0..16]: {:02X?}", &weights_interleaved[0].qs[0..16]);
    println!("  qs[64..80]: {:02X?}", &weights_interleaved[0].qs[64..80]);

    // Create input with all 1s
    let mut inputs_q8_0: Vec<BlockQ8_0> = Vec::new();
    let mut block = BlockQ8_0 { d: 0, qs: [0i8; 32] };
    block.d = fp32_to_fp16(1.0 / 127.0);
    for i in 0..32 {
        block.qs[i] = 127;
    }
    inputs_q8_0.push(block);

    // Expected output:
    // Column 0: 32 * 1.0 * (127 * 1/127) * (7 * 1/7) = 32 * 1.0 * 1.0 * 1.0 = 32.0
    // Column 1-7: 32 * 2.0 * 1.0 * 1.0 = 64.0
    // But wait, the Q4 quantization has offset -8, so:
    // Signed Q4 value for unsigned 15 is: 15 - 8 = 7
    // Dequant: 7 * scale = 7 * (1/7) = 1.0 for col 0
    // For col 1: 7 * (2/7) = 2.0

    // Compute manually
    println!("\nManual calculation:");
    for col in 0..nc {
        let val = if col == 0 { 1.0f32 } else { 2.0f32 };
        let scale = val / 7.0;
        let q = 7.0; // Signed value after de-offset
        let dequant = q * scale;
        let sum = 32.0 * dequant * 1.0; // 32 elements * weight value * input value (1.0)
        println!(
            "  Column {}: scale={}, dequant={}, expected sum={}",
            col, scale, dequant, sum
        );
    }
}

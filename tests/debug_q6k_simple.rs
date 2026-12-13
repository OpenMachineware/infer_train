// Simple Q6_K test to verify correctness
use infer_train::backend::arm::interleaved_gemm::gemm_q6_k_x8_q8_k_x4;
use infer_train::backend::arm::repack::{
    repack_input_q8_k, repack_weight_q6_k,
};
use infer_train::backend::arm::vec_dot::vec_dot_q6_k_q8_k;
use infer_train::types::{BlockQ6_K, BlockQ8_K, QK_K};

fn main() {
    println!("=== Simple Q6_K Test ===\n");

    // Create a simple weight block where all ql = 0x11, qh = 0, scales = 1
    // This means each element has ql_nibble = 1, qh_bits = 0
    // So q6_val = 1, q6_signed = 1 - 32 = -31
    let mut weight = BlockQ6_K {
        d: half::f16::to_bits(half::f16::from_f32(1.0)),
        ql: [0x11u8; 128], // Each byte: low nibble = 1, high nibble = 1
        qh: [0u8; 64],     // All high bits are 0
        scales: [1i8; 16], // All scales are 1
    };

    // Create a simple input block where all qs = 1
    let mut input = BlockQ8_K {
        d: 1.0f32,
        qs: [1i8; 256],
        bsums: [16i16; 16], // Each group of 16 sums to 16
    };

    // Expected calculation:
    // For each element: q6 = -31, q8 = 1
    // dot = -31 * 1 = -31
    // For each block (16 elements): sum = -31 * 16 = -496
    // For all 16 blocks: total = -496 * 16 = -7936
    // But we need to subtract bias: bias = 32 * scale * bsum = 32 * 1 * 16 = 512 per block
    // scaled_dot = -496 - 512 = -1008 per block
    // total = -1008 * 16 = -16128
    // Final = d * total = 1 * -16128 = -16128

    let vd_result = vec_dot_q6_k_q8_k(&vec![weight], &vec![input]);
    println!("Vec_dot result: {}", vd_result);
    println!("Expected: -16128.0");

    // Now test interleaved GEMM
    let weights = vec![weight; 8]; // 8 rows
    let inputs = vec![input; 4]; // 4 tokens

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

    println!("\nGEMM results for token 0:");
    for row in 0..8 {
        print!("{:.2} ", result[row]);
    }
    println!();

    // Check error
    let error = (result[0] - vd_result).abs();
    println!("\nError for row 0: {:.6}", error);
    if error < 0.1 {
        println!("✓ Test passed!");
    } else {
        println!("✗ Test failed!");
    }

    // Detailed debug for block 0
    println!("\n=== Manual calculation for Block 0 ===");
    let mut dot = 0i64;
    for e in 0..16 {
        // ql access for block 0 (using ql[0..16], low nibble)
        let ql_byte = weight.ql[e];
        let ql_nibble = ql_byte & 0x0F;

        // qh access for block 0 (using qh[0..16], bits 0-1)
        let qh_byte = weight.qh[e];
        let qh_bits = qh_byte & 0x03;

        let q6_val = ql_nibble | (qh_bits << 4);
        let q6_signed = (q6_val as i8).wrapping_sub(32) as i64;

        let q8_val = input.qs[e] as i64;
        dot += q6_signed * q8_val;

        if e < 4 {
            println!(
                "  e={}: ql=0x{:02x}, ql_nib={}, qh=0x{:02x}, qh_bits={}, q6={}, q8={}, dot={}",
                e, ql_byte, ql_nibble, qh_byte, qh_bits, q6_signed, q8_val, dot
            );
        }
    }

    let scale = weight.scales[0] as i64;
    let bsum = input.bsums[0] as i64;
    let bias = 32 * scale * bsum;
    let scaled_dot = dot * scale - bias;

    println!(
        "Block 0: dot={}, scale={}, bsum={}, bias={}, scaled_dot={}",
        dot, scale, bsum, bias, scaled_dot
    );

    // Check if ql has correct values
    println!("\n=== Check ql values ===");
    println!("ql[0..4] = {:?}", &weight.ql[0..4]);
    println!("ql[0] low nibble = {}", weight.ql[0] & 0x0F);
    println!("ql[0] high nibble = {}", (weight.ql[0] >> 4) & 0x0F);
}

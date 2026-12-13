// Trace vec_dot calculation
use infer_train::types::{BlockQ6_K, BlockQ8_K};

fn main() {
    println!("=== Trace vec_dot calculation ===\n");

    // Create weight with ql = 0x11, qh = 0, scales = 1
    let weight = BlockQ6_K {
        d: half::f16::to_bits(half::f16::from_f32(1.0)),
        ql: [0x11u8; 128],
        qh: [0u8; 64],
        scales: [1i8; 16],
    };

    // Create input with qs = 1, bsums = 16
    let input = BlockQ8_K {
        d: 1.0f32,
        qs: [1i8; 256],
        bsums: [16i16; 16],
    };

    // Manual calculation matching vec_dot logic

    // For each element: q6 = 1 (unsigned), q6_signed = -31
    // dot per element = -31 * 1 = -31
    // dot per block (16 elements) = -31 * 16 = -496

    // In vec_dot, isum accumulates scale * dot:
    // isum += scale[0] * dot_block_0 = 1 * -496 = -496
    // isum += scale[1] * dot_block_1 = 1 * -496 = -496
    // ...
    // isum = -496 * 16 = -7936

    let isum = -496i32 * 16;
    println!("isum (scale * dot for 16 blocks): {}", isum);

    // Now compute isum_mins = sum(bsums[k] * scales[k])
    // bsums = [16; 16], scales = [1; 16]
    // isum_mins = 16 * 1 * 16 = 256

    let mut isum_mins = 0i32;
    for k in 0..16 {
        isum_mins += input.bsums[k] as i32 * weight.scales[k] as i32;
    }
    println!("isum_mins (bsums * scales): {}", isum_mins);

    // Apply bias correction
    let corrected = isum - 32 * isum_mins;
    println!("corrected (isum - 32 * isum_mins): {}", corrected);

    // Final result
    let d = half::f16::from_bits(weight.d).to_f32() * input.d;
    println!("d (weight.d * input.d): {}", d);
    println!("final (d * corrected): {}", d * corrected as f32);

    // Now check if vec_dot returns the same
    use infer_train::backend::arm::vec_dot::vec_dot_q6_k_q8_k;
    let result = unsafe { vec_dot_q6_k_q8_k(&vec![weight], &vec![input]) };
    println!("\nvec_dot result: {}", result);

    // Check the difference
    println!("Expected: {}", d * corrected as f32);
    println!("Diff: {}", (result - d * corrected as f32).abs());

    // If vec_dot returns -7936, it means isum_mins was 0
    // Let's verify: -7936 - 32 * 256 = -7936 - 8192 = -16128
    // But if isum_mins = 0: -7936 - 32 * 0 = -7936

    // So the issue is that isum_mins is being computed as 0!
    // Let me check the NEON computation...

    println!("\n=== NEON simulation ===");

    // q8sums_0 = vld1q_s16(bsums[0..8]) = [16, 16, 16, 16, 16, 16, 16, 16]
    // q8sums_1 = vld1q_s16(bsums[8..16]) = [16, 16, 16, 16, 16, 16, 16, 16]
    // scales_vec = vld1q_s8(scales[0..16]) = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]

    // scales_i16_0 = vmovl_s8(vget_low_s8(scales_vec)) = [1, 1, 1, 1, 1, 1, 1, 1] (as i16)
    // scales_i16_1 = vmovl_s8(vget_high_s8(scales_vec)) = [1, 1, 1, 1, 1, 1, 1, 1] (as i16)

    // prod_0 = vmull_s16(vget_low_s16(q8sums_0), vget_low_s16(scales_i16_0))
    //        = vmull_s16([16, 16, 16, 16], [1, 1, 1, 1])
    //        = [16, 16, 16, 16] (as i32)

    // Wait, vmull_s16 takes 2 int16x4_t and returns int32x4_t
    // Each element is multiplied: result[i] = a[i] * b[i]
    // So prod_0 = [16, 16, 16, 16]

    // Similarly: prod_1 = [16, 16, 16, 16]
    //            prod_2 = [16, 16, 16, 16]
    //            prod_3 = [16, 16, 16, 16]

    // isum_mins = vaddvq_s32(prod_0 + prod_1 + prod_2 + prod_3)
    //           = sum([16, 16, 16, 16] + [16, 16, 16, 16] + [16, 16, 16, 16] + [16, 16, 16, 16])
    //           = sum([32, 32, 32, 32] + [32, 32, 32, 32])
    //           = sum([64, 64, 64, 64])
    //           = 256

    println!("Expected isum_mins from NEON: 256");
}

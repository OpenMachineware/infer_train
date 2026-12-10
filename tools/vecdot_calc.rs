// Detailed debug of Q4_K vec_dot calculation

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

#[cfg(target_arch = "aarch64")]
fn main() {
    println!("=== Q4_K vec_dot Detailed Calculation ===");

    // Q4 values: [0, 5, 10, 15, ...] -> packed as 4-bit pairs
    // Each byte contains two 4-bit values
    let qs: [u8; 128] = core::array::from_fn(|j| (j * 5 % 256) as u8);

    // Q8 values: [0, 3, 6, 9, ...]
    let q8: [i8; 256] = core::array::from_fn(|j| (j * 3 % 256) as i8);

    // Scales: [0, 3, 6, 9, 8, 11, 14, 1]
    let scales: [u8; 8] = [0, 3, 6, 9, 8, 11, 14, 1];

    println!("qs[:16] = {:?}", &qs[..16]);
    println!("q8[:16] = {:?}", &q8[..16]);
    println!("scales = {:?}", scales);

    // Manually compute sumi1 and sumi2
    let mut sumi1 = 0i32;
    let mut sumi2 = 0i32;

    // Process 4 blocks of 64 elements each (j = 0..4)
    for j in 0..4 {
        // Load 32 bytes of qs (contains 64 4-bit values)
        // But we process as: low nibbles (32 values) and high nibbles (32 values)
        // Each block of 32 q4 values is paired with 32 q8 values

        // For block j, we process:
        // - Low nibbles of qs[j*32..j*32+32] with q8[j*64..j*64+32] -> scales[2*j]
        // - High nibbles of qs[j*32..j*32+32] with q8[j*64+32..j*64+64] -> scales[2*j+1]

        let mut dot_low = 0i32;
        let mut dot_high = 0i32;

        for k in 0..32 {
            let q4_byte = qs[j * 32 + k];
            let q4_low = (q4_byte & 0x0f) as i32; // 0-15
            let q4_high = ((q4_byte >> 4) & 0x0f) as i32; // 0-15

            let q8_low = q8[j * 64 + k] as i32;
            let q8_high = q8[j * 64 + 32 + k] as i32;

            dot_low += q4_low * q8_low;
            dot_high += q4_high * q8_high;
        }

        sumi1 += dot_low * scales[2 * j] as i32;
        sumi2 += dot_high * scales[2 * j + 1] as i32;

        println!(
            "Block {}: dot_low={}, dot_high={}, scale_low={}, scale_high={}, contrib1={}, contrib2={}",
            j,
            dot_low,
            dot_high,
            scales[2 * j],
            scales[2 * j + 1],
            dot_low * scales[2 * j] as i32,
            dot_high * scales[2 * j + 1] as i32
        );
    }

    println!("\nsumi1 = {}", sumi1);
    println!("sumi2 = {}", sumi2);
    println!("sumi1 + sumi2 = {}", sumi1 + sumi2);

    // Also compute using SIMD
    unsafe {
        let m4b = vdupq_n_u8(0x0F);
        let vzero = vdupq_n_s32(0);

        let mut sumi1_simd = 0i32;
        let mut sumi2_simd = 0i32;

        for j in 0..4 {
            let q4bits = vld1q_u8_x2(qs.as_ptr().add(j * 32));
            let q4l_0 = vreinterpretq_s8_u8(vandq_u8(q4bits.0, m4b));
            let q4l_1 = vreinterpretq_s8_u8(vandq_u8(q4bits.1, m4b));

            let q8bytes = vld1q_s8_x2(q8.as_ptr().add(j * 64));
            let p1 =
                vdotq_s32(vdotq_s32(vzero, q4l_0, q8bytes.0), q4l_1, q8bytes.1);
            sumi1_simd += vaddvq_s32(p1) * scales[2 * j] as i32;

            let q8bytes2 = vld1q_s8_x2(q8.as_ptr().add(j * 64 + 32));
            let q4h_0 = vreinterpretq_s8_u8(vshrq_n_u8(q4bits.0, 4));
            let q4h_1 = vreinterpretq_s8_u8(vshrq_n_u8(q4bits.1, 4));
            let p2 = vdotq_s32(
                vdotq_s32(vzero, q4h_0, q8bytes2.0),
                q4h_1,
                q8bytes2.1,
            );
            sumi2_simd += vaddvq_s32(p2) * scales[2 * j + 1] as i32;
        }

        println!("\nSIMD:");
        println!("sumi1_simd = {}", sumi1_simd);
        println!("sumi2_simd = {}", sumi2_simd);
        println!("sumi1_simd + sumi2_simd = {}", sumi1_simd + sumi2_simd);
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This debug requires aarch64 architecture");
}

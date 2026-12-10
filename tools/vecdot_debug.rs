// Debug Q4_K vec_dot to understand the difference

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::vec_dot::vec_dot_q4_k_q8_k_neon;
#[cfg(target_arch = "aarch64")]
use infer_train::types::{BlockQ4_K, BlockQ8_K};

#[cfg(target_arch = "aarch64")]
fn main() {
    println!("=== Q4_K vec_dot Debug ===");

    // Create first block
    let x = BlockQ4_K {
        d: half::f16::from_f32(1.0).to_bits(),
        dmin: half::f16::from_f32(0.0).to_bits(),
        scales: [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33],
        qs: core::array::from_fn(|j| (j * 5 % 256) as u8),
    };

    let y = BlockQ8_K {
        d: 1.0,
        qs: core::array::from_fn(|j| (j * 3 % 256) as i8),
        bsums: core::array::from_fn(|j| j as i16),
    };

    // Print raw data
    println!("x.d = {}", half::f16::from_bits(x.d).to_f32());
    println!("x.dmin = {}", half::f16::from_bits(x.dmin).to_f32());
    println!("x.scales = {:?}", x.scales);
    println!("x.qs[:16] = {:?}", &x.qs[..16]);
    println!("y.d = {}", y.d);
    println!("y.bsums = {:?}", y.bsums);
    println!("y.qs[:16] = {:?}", &y.qs[..16]);

    // Compute reference result manually
    // q8sums = pairwise add of bsums
    let q8sums: [i16; 8] = [
        y.bsums[0] + y.bsums[1],
        y.bsums[2] + y.bsums[3],
        y.bsums[4] + y.bsums[5],
        y.bsums[6] + y.bsums[7],
        y.bsums[8] + y.bsums[9],
        y.bsums[10] + y.bsums[11],
        y.bsums[12] + y.bsums[13],
        y.bsums[14] + y.bsums[15],
    ];
    println!("q8sums (pairwise add) = {:?}", q8sums);

    // mins from scales decoding
    // mins8[0] = utmp[1] & 0x3f3f3f3f = scales[1..4] as u32 & mask
    // Need to reinterpret scales as u32 array
    let utmp: [u32; 4] = [
        u32::from_le_bytes([
            x.scales[0],
            x.scales[1],
            x.scales[2],
            x.scales[3],
        ]),
        u32::from_le_bytes([
            x.scales[4],
            x.scales[5],
            x.scales[6],
            x.scales[7],
        ]),
        u32::from_le_bytes([
            x.scales[8],
            x.scales[9],
            x.scales[10],
            x.scales[11],
        ]),
        0,
    ];
    println!("utmp (initial) = {:?}", utmp);

    // Extract mins
    let mins8_0 = utmp[1] & 0x3f3f3f3f;
    let mins8_1 =
        ((utmp[2] >> 4) & 0x0f0f0f0f) | (((utmp[1] >> 6) & 0x03030303) << 4);
    println!("mins8 raw: {:08x}, {:08x}", mins8_0, mins8_1);

    // Convert to i16 array
    let mins: [i16; 8] = [
        (mins8_0 & 0x3f) as i16,
        ((mins8_0 >> 8) & 0x3f) as i16,
        ((mins8_0 >> 16) & 0x3f) as i16,
        ((mins8_0 >> 24) & 0x3f) as i16,
        (mins8_1 & 0x3f) as i16,
        ((mins8_1 >> 8) & 0x3f) as i16,
        ((mins8_1 >> 16) & 0x3f) as i16,
        ((mins8_1 >> 24) & 0x3f) as i16,
    ];
    println!("mins = {:?}", mins);

    // prod = dot product of q8sums and mins
    let prod: i32 = (q8sums[0] as i32 * mins[0] as i32)
        + (q8sums[1] as i32 * mins[1] as i32)
        + (q8sums[2] as i32 * mins[2] as i32)
        + (q8sums[3] as i32 * mins[3] as i32)
        + (q8sums[4] as i32 * mins[4] as i32)
        + (q8sums[5] as i32 * mins[5] as i32)
        + (q8sums[6] as i32 * mins[6] as i32)
        + (q8sums[7] as i32 * mins[7] as i32);
    println!("prod (q8sums . mins) = {}", prod);

    // Compute final result: sum = d * (sumi1 + sumi2) - dmin * prod
    let d = y.d * half::f16::from_bits(x.d).to_f32();
    let dmin = y.d * half::f16::from_bits(x.dmin).to_f32();
    println!("d = {}, dmin = {}", d, dmin);

    // sumi1 + sumi2 from manual calculation
    let sumi1 = -83008i32;
    let sumi2 = 189488i32;
    let final_sum = d * (sumi1 + sumi2) as f32 - dmin * prod as f32;
    println!("Expected final sum = {}", final_sum);

    // Call SIMD function
    let result = unsafe {
        vec_dot_q4_k_q8_k_neon(
            &x as *const _ as *const u8,
            &y as *const _ as *const u8,
            1,
        )
    };
    println!("\nSIMD result: {:.6}", result);

    // Check scales extraction after modification
    let mut utmp2 = utmp;
    utmp2[1] = (utmp2[2] & 0x0f0f0f0f) | (((utmp2[0] >> 6) & 0x03030303) << 4);
    utmp2[0] &= 0x3f3f3f3f;
    println!("\nutmp after modification = {:?}", utmp2);

    let scales_bytes: [u8; 12] = [
        (utmp2[0] & 0xff) as u8,
        ((utmp2[0] >> 8) & 0xff) as u8,
        ((utmp2[0] >> 16) & 0xff) as u8,
        ((utmp2[0] >> 24) & 0xff) as u8,
        (utmp2[1] & 0xff) as u8,
        ((utmp2[1] >> 8) & 0xff) as u8,
        ((utmp2[1] >> 16) & 0xff) as u8,
        ((utmp2[1] >> 24) & 0xff) as u8,
        0,
        0,
        0,
        0, // scales[8..11] are 0
    ];
    println!("scales bytes = {:?}", scales_bytes);
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This debug requires aarch64 architecture");
}

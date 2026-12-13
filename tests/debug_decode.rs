// Debug scales/mins decoding
use std::arch::aarch64::*;

const KMASK1: u32 = 0x3f3f3f3f;
const KMASK2: u32 = 0x0f0f0f0f;
const KMASK3: u32 = 0x03030303;

/// Original decode from work function
unsafe fn decode_original(scales_ptr: *const u8) -> (int16x8_t, int16x8_t) {
    let mut sm: [u32; 3] = [0, 0, 0];
    std::ptr::copy_nonoverlapping(scales_ptr, sm.as_mut_ptr() as *mut u8, 12);

    let mins_0_3 = sm[1] & KMASK1;
    let mins_4_7 = ((sm[2] >> 4) & KMASK2) | (((sm[1] >> 6) & KMASK3) << 4);
    let mins_u32: [u32; 2] = [mins_0_3, mins_4_7];
    let q5sb_mins = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(
        mins_u32.as_ptr() as *const u8
    )));

    let scales_u32: [u32; 2] =
        [sm[0] & KMASK1, (sm[2] & KMASK2) | (((sm[0] >> 6) & KMASK3) << 4)];
    let mut scales_bytes: [u8; 8] = [0; 8];
    std::ptr::copy_nonoverlapping(
        scales_u32.as_ptr() as *const u8,
        scales_bytes.as_mut_ptr(),
        8,
    );
    let q5sb_scales =
        vreinterpretq_s16_u16(vmovl_u8(vld1_u8(scales_bytes.as_ptr())));

    (q5sb_scales, q5sb_mins)
}

/// New decode using helper function
unsafe fn decode_new(scales_ptr: *const u8) -> (int16x8_t, int16x8_t) {
    let mut q5sb_mins = vdupq_n_s16(0);
    let mut aux_q5sb: [i8; 8] = [0; 8];

    // Inline decode_scales_mins
    let mut sm: [u32; 3] = [0; 3];
    std::ptr::copy_nonoverlapping(scales_ptr, sm.as_mut_ptr() as *mut u8, 12);

    let mins_0_3 = sm[1] & KMASK1;
    let mins_4_7 = ((sm[2] >> 4) & KMASK2) | (((sm[1] >> 6) & KMASK3) << 4);

    let mins_u32 = vcreate_u32(mins_0_3 as u64 | ((mins_4_7 as u64) << 32));
    q5sb_mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins_u32)));

    let scales_u32_0 = sm[0] & KMASK1;
    let scales_u32_1 = (sm[2] & KMASK2) | (((sm[0] >> 6) & KMASK3) << 4);
    let scales_u32: [u32; 2] = [scales_u32_0, scales_u32_1];

    std::ptr::copy_nonoverlapping(
        scales_u32.as_ptr() as *const u8,
        aux_q5sb.as_mut_ptr() as *mut u8,
        8,
    );

    let q5sb_scales = vmovl_s8(vld1_s8(aux_q5sb.as_ptr()));

    (q5sb_scales, q5sb_mins)
}

fn main() {
    println!("=== Decode Comparison Test ===\n");

    // Create a test scales buffer (12 bytes per sub-block)
    let scales_bytes: [u8; 12] = [
        0x09, 0x25, 0x65, 0xA0, 0xED, 0x09, 0x75, 0x45, 0xC4, 0x11, 0x4E, 0x05,
    ];

    unsafe {
        let (scales_orig, mins_orig) = decode_original(scales_bytes.as_ptr());
        let (scales_new, mins_new) = decode_new(scales_bytes.as_ptr());

        // Extract values
        let mut orig_scales_arr: [i16; 8] = [0; 8];
        let mut orig_mins_arr: [i16; 8] = [0; 8];
        let mut new_scales_arr: [i16; 8] = [0; 8];
        let mut new_mins_arr: [i16; 8] = [0; 8];

        vst1q_s16(orig_scales_arr.as_mut_ptr(), scales_orig);
        vst1q_s16(orig_mins_arr.as_mut_ptr(), mins_orig);
        vst1q_s16(new_scales_arr.as_mut_ptr(), scales_new);
        vst1q_s16(new_mins_arr.as_mut_ptr(), mins_new);

        println!("Input bytes: {:?}", scales_bytes);
        println!();
        println!("Original scales: {:?}", orig_scales_arr);
        println!("New scales:      {:?}", new_scales_arr);
        println!();
        println!("Original mins: {:?}", orig_mins_arr);
        println!("New mins:      {:?}", new_mins_arr);
        println!();

        // Check differences
        let mut max_scales_diff = 0i16;
        let mut max_mins_diff = 0i16;
        for i in 0..8 {
            let scales_diff = (orig_scales_arr[i] - new_scales_arr[i]).abs();
            let mins_diff = (orig_mins_arr[i] - new_mins_arr[i]).abs();
            max_scales_diff = max_scales_diff.max(scales_diff);
            max_mins_diff = max_mins_diff.max(mins_diff);
        }

        println!("Max scales diff: {}", max_scales_diff);
        println!("Max mins diff: {}", max_mins_diff);

        if max_scales_diff == 0 && max_mins_diff == 0 {
            println!("✓ Decoding matches!");
        } else {
            println!("✗ Decoding differs!");
        }
    }
}

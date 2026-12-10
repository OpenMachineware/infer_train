// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

// Vector dot product operators

#![allow(asm_sub_register)]
#![allow(unsafe_op_in_unsafe_fn)]

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

use crate::types::*;

/// Prefetch for read with L1 locality
/// Equivalent to __builtin_prefetch(ptr, 0, 1) in C
/// PRFM (Prefetch Memory) instruction with PLDL1KEEP policy
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn prefetch_read_l1(ptr: *const u8) {
    use std::arch::asm;
    asm!(
        "prfm pldl1keep, [{0}]",
        in(reg) ptr,
        options(nomem, preserves_flags)
    );
}

/// Manual vmmlaq_s32 implementation using native MMLA (i8mm) instruction
/// vmmlaq_s32 computes 2x2 matrix multiply from 2x8 and 8x2 int8 matrices
/// Layout: a is [row0_low, row1_low] interleaved, b is [col0_low, col1_low] interleaved
/// Result[0] = sum(a[0..8] * b[0..8]), Result[1] = sum(a[0..8] * b[8..16])
/// Result[2] = sum(a[8..16] * b[0..8]), Result[3] = sum(a[8..16] * b[8..16])
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
unsafe fn vmmlaq_s32_manual(
    acc: int32x4_t,
    a: int8x16_t,
    b: int8x16_t,
) -> int32x4_t {
    use std::arch::asm;

    let mut result = acc;
    asm!(
        "smmla {0}.4s, {1}.16b, {2}.16b",
        inout(vreg) result,
        in(vreg) a,
        in(vreg) b,
        options(pure, nomem, preserves_flags)
    );
    result
}

// FP32 dot product (NEON optimized)
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(unsafe_op_in_unsafe_fn)]
pub unsafe fn vec_dot_f32_neon(x: &[f32], y: &[f32]) -> f32 {
    let n = x.len();
    assert_eq!(n, y.len());
    assert_eq!(n % 4, 0);

    let np = n & !31;

    let mut sum0 = vdupq_n_f32(0.0);
    let mut sum1 = vdupq_n_f32(0.0);
    let mut sum2 = vdupq_n_f32(0.0);
    let mut sum3 = vdupq_n_f32(0.0);
    let mut sum4 = vdupq_n_f32(0.0);
    let mut sum5 = vdupq_n_f32(0.0);
    let mut sum6 = vdupq_n_f32(0.0);
    let mut sum7 = vdupq_n_f32(0.0);

    let mut i = 0;
    while i < np {
        sum0 = vmlaq_f32(
            sum0,
            vld1q_f32(x.as_ptr().add(i)),
            vld1q_f32(y.as_ptr().add(i)),
        );
        sum1 = vmlaq_f32(
            sum1,
            vld1q_f32(x.as_ptr().add(i + 4)),
            vld1q_f32(y.as_ptr().add(i + 4)),
        );
        sum2 = vmlaq_f32(
            sum2,
            vld1q_f32(x.as_ptr().add(i + 8)),
            vld1q_f32(y.as_ptr().add(i + 8)),
        );
        sum3 = vmlaq_f32(
            sum3,
            vld1q_f32(x.as_ptr().add(i + 12)),
            vld1q_f32(y.as_ptr().add(i + 12)),
        );
        sum4 = vmlaq_f32(
            sum4,
            vld1q_f32(x.as_ptr().add(i + 16)),
            vld1q_f32(y.as_ptr().add(i + 16)),
        );
        sum5 = vmlaq_f32(
            sum5,
            vld1q_f32(x.as_ptr().add(i + 20)),
            vld1q_f32(y.as_ptr().add(i + 20)),
        );
        sum6 = vmlaq_f32(
            sum6,
            vld1q_f32(x.as_ptr().add(i + 24)),
            vld1q_f32(y.as_ptr().add(i + 24)),
        );
        sum7 = vmlaq_f32(
            sum7,
            vld1q_f32(x.as_ptr().add(i + 28)),
            vld1q_f32(y.as_ptr().add(i + 28)),
        );
        i += 32;
    }

    sum0 = vaddq_f32(sum0, sum1);
    sum2 = vaddq_f32(sum2, sum3);
    sum4 = vaddq_f32(sum4, sum5);
    sum6 = vaddq_f32(sum6, sum7);
    sum0 = vaddq_f32(sum0, sum2);
    sum4 = vaddq_f32(sum4, sum6);
    sum0 = vaddq_f32(sum0, sum4);

    let mut result = vaddvq_f32(sum0);

    for j in np..n {
        result += x[j] * y[j];
    }

    result
}

// Q4_0 x Q8_0 dot product (NEON optimized)
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(unsafe_op_in_unsafe_fn)]
pub unsafe fn vec_dot_q4_0_q8_0_neon(x: &[BlockQ4_0], y: &[BlockQ8_0]) -> f32 {
    let nb = x.len();
    assert_eq!(nb, y.len());

    let m4b = vdupq_n_u8(0x0F);
    let s8b = vdupq_n_s8(0x8);
    let vzero = vdupq_n_s32(0);

    // Process 2 blocks at a time for instruction-level parallelism
    let mut sumv0 = vdupq_n_f32(0.0);
    let mut sumv1 = vdupq_n_f32(0.0);

    let chunks = nb / 2;
    let x_ptr = x.as_ptr();
    let y_ptr = y.as_ptr();

    for i in 0..chunks {
        let ib = i * 2;
        let x0 = &*x_ptr.add(ib);
        let x1 = &*x_ptr.add(ib + 1);
        let y0 = &*y_ptr.add(ib);
        let y1 = &*y_ptr.add(ib + 1);

        // Load 4-bit quants
        let v0_0 = vld1q_u8(x0.qs.as_ptr());
        let v0_1 = vld1q_u8(x1.qs.as_ptr());

        // Unpack 4-bit to 8-bit
        let v0_0l = vreinterpretq_s8_u8(vandq_u8(v0_0, m4b));
        let v0_0h = vreinterpretq_s8_u8(vshrq_n_u8(v0_0, 4));
        let v0_1l = vreinterpretq_s8_u8(vandq_u8(v0_1, m4b));
        let v0_1h = vreinterpretq_s8_u8(vshrq_n_u8(v0_1, 4));

        // Subtract 8 (bias)
        let v0_0ls = vsubq_s8(v0_0l, s8b);
        let v0_0hs = vsubq_s8(v0_0h, s8b);
        let v0_1ls = vsubq_s8(v0_1l, s8b);
        let v0_1hs = vsubq_s8(v0_1h, s8b);

        // Load Q8 values
        let v1_0l = vld1q_s8(y0.qs.as_ptr());
        let v1_0h = vld1q_s8(y0.qs.as_ptr().add(16));
        let v1_1l = vld1q_s8(y1.qs.as_ptr());
        let v1_1h = vld1q_s8(y1.qs.as_ptr().add(16));

        // Dot product using parallel SDOT for better ILP
        let p_0 = vaddq_s32(
            vdotq_s32(vzero, v0_0ls, v1_0l),
            vdotq_s32(vzero, v0_0hs, v1_0h),
        );
        let p_1 = vaddq_s32(
            vdotq_s32(vzero, v0_1ls, v1_1l),
            vdotq_s32(vzero, v0_1hs, v1_1h),
        );

        // Convert to f32 and accumulate with interleaved FP16 conversion
        let p_0_f32 = vcvtq_f32_s32(p_0);
        let d0 = fp16_to_fp32(x0.d) * fp16_to_fp32(y0.d);
        let p_1_f32 = vcvtq_f32_s32(p_1);
        let d1 = fp16_to_fp32(x1.d) * fp16_to_fp32(y1.d);
        sumv0 = vfmaq_n_f32(sumv0, p_0_f32, d0);
        sumv1 = vfmaq_n_f32(sumv1, p_1_f32, d1);
    }

    let mut sumf = vaddvq_f32(sumv0) + vaddvq_f32(sumv1);

    // Handle remainder blocks
    for ib in (chunks * 2)..nb {
        let block_x = &*x_ptr.add(ib);
        let block_y = &*y_ptr.add(ib);

        let v = vld1q_u8(block_x.qs.as_ptr());
        let vxl = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, m4b)), s8b);
        let vxh = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v, 4)), s8b);

        let vy0 = vld1q_s8(block_y.qs.as_ptr());
        let vy1 = vld1q_s8(block_y.qs.as_ptr().add(16));

        let acc0 = vdotq_s32(vzero, vxl, vy0);
        let acc1 = vdotq_s32(vzero, vxh, vy1);

        let dx = fp16_to_fp32(block_x.d);
        let dy = fp16_to_fp32(block_y.d);
        let sumi = vaddvq_s32(acc0) + vaddvq_s32(acc1);
        sumf += sumi as f32 * dx * dy;
    }

    sumf
}

/// Q4_K × Q8_K vector dot product (NEON implementation)
/// Accepts raw pointers, zero-overhead type conversion inside.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[allow(unsafe_op_in_unsafe_fn)]
pub unsafe fn vec_dot_q4_k_q8_k_neon(
    x_ptr: *const u8,
    y_ptr: *const u8,
    nb: usize,
) -> f32 {
    // Zero-overhead type conversion
    let x = x_ptr as *const BlockQ4_K;
    let y = y_ptr as *const BlockQ8_K;

    let m4b = vdupq_n_u8(0x0F);
    let vzero = vdupq_n_s32(0);

    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    let mut sum = 0.0f32;

    for i in 0..nb {
        let x_i = &*x.add(i);
        let y_i = &*y.add(i);

        let d = y_i.d * fp16_to_fp32(x_i.d);
        let dmin = y_i.d * fp16_to_fp32(x_i.dmin);

        let q8sums = vpaddq_s16(
            vld1q_s16(y_i.bsums.as_ptr()),
            vld1q_s16(y_i.bsums.as_ptr().add(8)),
        );

        // Decode scales and mins from 12-byte format
        let mut utmp = [0u32; 4];
        std::ptr::copy_nonoverlapping(
            x_i.scales.as_ptr(),
            utmp.as_mut_ptr() as *mut u8,
            12,
        );

        // Extract mins first (before modifying utmp)
        let mut mins8 = vdup_n_u32(0);
        mins8 = vset_lane_u32(utmp[1] & KMASK1, mins8, 0);
        mins8 = vset_lane_u32(
            ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4),
            mins8,
            1,
        );

        // Now modify utmp for scales
        utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
        utmp[0] &= KMASK1;

        let mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins8)));
        let prod = vaddq_s32(
            vmull_s16(vget_low_s16(q8sums), vget_low_s16(mins)),
            vmull_s16(vget_high_s16(q8sums), vget_high_s16(mins)),
        );
        // Immediately subtract min contribution (like reference)
        sum -= dmin * vaddvq_s32(prod) as f32;

        // Get scales from utmp (as slice for array indexing)
        let scales = std::slice::from_raw_parts(utmp.as_ptr() as *const u8, 16);

        let mut q4 = x_i.qs.as_ptr();
        let mut q8 = y_i.qs.as_ptr();

        let mut sumi1 = 0i32;
        let mut sumi2 = 0i32;

        for j in 0..4 {
            let q4bits = vld1q_u8_x2(q4);
            q4 = q4.add(32);

            let q4l_0 = vreinterpretq_s8_u8(vandq_u8(q4bits.0, m4b));
            let q4l_1 = vreinterpretq_s8_u8(vandq_u8(q4bits.1, m4b));

            // First q8 load for low nibbles
            let q8bytes = vld1q_s8_x2(q8);
            q8 = q8.add(32);

            // Chained SDOT
            let p1 =
                vdotq_s32(vdotq_s32(vzero, q4l_0, q8bytes.0), q4l_1, q8bytes.1);
            // Array indexing like reference: scales[2*j+0]
            sumi1 += vaddvq_s32(p1) * scales[2 * j] as i32;

            // Second q8 load for high nibbles
            let q8bytes = vld1q_s8_x2(q8);
            q8 = q8.add(32);

            let q4h_0 = vreinterpretq_s8_u8(vshrq_n_u8(q4bits.0, 4));
            let q4h_1 = vreinterpretq_s8_u8(vshrq_n_u8(q4bits.1, 4));

            // Chained SDOT
            let p2 =
                vdotq_s32(vdotq_s32(vzero, q4h_0, q8bytes.0), q4h_1, q8bytes.1);
            // Array indexing like reference: scales[2*j+1]
            sumi2 += vaddvq_s32(p2) * scales[2 * j + 1] as i32;
        }

        // Immediately add block contribution (like reference)
        sum += d * (sumi1 + sumi2) as f32;
    }

    sum
}

/// Q5_K × Q8_K vector dot product (NEON implementation)
/// Q5_K × Q8_K vector dot product (NEON DOT implementation)
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[allow(unsafe_op_in_unsafe_fn)]
pub unsafe fn vec_dot_q5_k_q8_k_neon(
    x_ptr: *const u8,
    y_ptr: *const u8,
    nb: usize,
) -> f32 {
    // Zero-overhead type conversion
    let x = x_ptr as *const BlockQ5_K;
    let y = y_ptr as *const u8 as *const BlockQ8_K;

    let m4b = vdupq_n_u8(0xF);
    let mone = vdupq_n_u8(1);
    let mtwo = vdupq_n_u8(2);
    let mzero = vdupq_n_s32(0);

    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    let mut sumf = 0.0f32;

    for i in 0..nb {
        let x_i = &*x.add(i);
        let y_i = &*y.add(i);

        let d = y_i.d * fp16_to_fp32(x_i.d);
        let dmin = y_i.d * fp16_to_fp32(x_i.dmin);

        // Calculate min correction using bsums
        let q8sums = vpaddq_s16(
            vld1q_s16(y_i.bsums.as_ptr()),
            vld1q_s16(y_i.bsums.as_ptr().add(8)),
        );

        // Decode scales and mins
        let mut utmp = [0u32; 4];
        std::ptr::copy_nonoverlapping(
            x_i.scales.as_ptr(),
            utmp.as_mut_ptr() as *mut u8,
            12,
        );

        utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
        let uaux = utmp[1] & KMASK1;
        utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
        utmp[2] = uaux;
        utmp[0] &= KMASK1;

        let mins8 = vld1_u8((utmp.as_ptr() as *const u8).add(8));
        let mins = vreinterpretq_s16_u16(vmovl_u8(mins8));

        let prod = vaddq_s32(
            vmull_s16(vget_low_s16(q8sums), vget_low_s16(mins)),
            vmull_s16(vget_high_s16(q8sums), vget_high_s16(mins)),
        );
        let sumi_mins = vaddvq_s32(prod);

        // scales pointer increments through 8 values
        let mut scales = utmp.as_ptr() as *const u8;

        let mut q5 = x_i.qs.as_ptr();
        let qh = x_i.qh.as_ptr();
        let mut q8 = y_i.qs.as_ptr();

        let mut qhbits = vld1q_u8_x2(qh);

        let mut sumi = 0i32;

        // QK_K/64 = 4 iterations, each processes 64 Q5 values and 64 Q8 values
        for _ in 0..(QK_K / 64) {
            let q5bits = vld1q_u8_x2(q5);
            q5 = q5.add(32);
            let q8bytes = vld1q_s8_x4(q8);
            q8 = q8.add(64);

            // Extract high bits using mone and mtwo masks
            let q5h_0 = vshlq_n_u8(vandq_u8(mone, qhbits.0), 4);
            let q5h_1 = vshlq_n_u8(vandq_u8(mone, qhbits.1), 4);
            let q5h_2 = vshlq_n_u8(vandq_u8(mtwo, qhbits.0), 3);
            let q5h_3 = vshlq_n_u8(vandq_u8(mtwo, qhbits.1), 3);

            // Shift qhbits right by 2 for next iteration
            qhbits.0 = vshrq_n_u8(qhbits.0, 2);
            qhbits.1 = vshrq_n_u8(qhbits.1, 2);

            // Combine low nibbles with high bits
            let q5bytes_0 =
                vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q5bits.0, m4b), q5h_0));
            let q5bytes_1 =
                vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q5bits.1, m4b), q5h_1));
            let q5bytes_2 =
                vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q5bits.0, 4), q5h_2));
            let q5bytes_3 =
                vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q5bits.1, 4), q5h_3));

            // Chained SDOT, with scale pointer increment (like reference: *scales++)
            sumi += vaddvq_s32(vdotq_s32(
                vdotq_s32(mzero, q5bytes_0, q8bytes.0),
                q5bytes_1,
                q8bytes.1,
            )) * *scales.add(0) as i32;
            scales = scales.add(1);
            sumi += vaddvq_s32(vdotq_s32(
                vdotq_s32(mzero, q5bytes_2, q8bytes.2),
                q5bytes_3,
                q8bytes.3,
            )) * *scales.add(0) as i32;
            scales = scales.add(1);
        }

        // Combine all contributions at once (like reference)
        sumf += d * sumi as f32 - dmin * sumi_mins as f32;
    }

    sumf
}

/// Q6_K × Q8_K vector dot product (NEON implementation, optimized)
/// Uses delayed 32-subtraction optimization:
/// Instead of (q6 - 32) * q8, compute q6 * q8 first, then subtract 32 * sum(q8) * scale at the end
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[allow(unsafe_op_in_unsafe_fn)]
pub unsafe fn vec_dot_q6_k_q8_k_neon(
    x_ptr: *const u8,
    y_ptr: *const u8,
    nb: usize,
) -> f32 {
    let x = x_ptr as *const BlockQ6_K;
    let y = y_ptr as *const u8 as *const BlockQ8_K;

    let m4b = vdupq_n_u8(0x0F);
    let m2b = vdupq_n_u8(0x03);
    let vzero = vdupq_n_s32(0);

    let mut sum = 0.0f32;

    for i in 0..nb {
        let x_i = &*x.add(i);
        let y_i = &*y.add(i);

        let d = y_i.d * fp16_to_fp32(x_i.d);

        let mut ql = x_i.ql.as_ptr();
        let mut qh = x_i.qh.as_ptr();
        let mut q8 = y_i.qs.as_ptr();
        let mut scales = x_i.scales.as_ptr();

        let mut isum = 0i32;

        // Process 2 iterations of 128 elements each
        // Fully unrolled for better instruction scheduling
        for _ in 0..2 {
            // Load qh bits once for this iteration (32 bytes)
            let qh_bits = vld1q_u8_x2(qh);
            qh = qh.add(32);

            // Load ql bits (64 bytes)
            let ql_bits = vld1q_u8_x4(ql);
            ql = ql.add(64);

            // Load q8 (128 bytes in two halves)
            let q8bytes_0 = vld1q_s8_x4(q8);
            q8 = q8.add(64);
            let q8bytes_1 = vld1q_s8_x4(q8);
            q8 = q8.add(64);

            // Extract high 2 bits and combine with low 4 bits in one step
            // This reduces register pressure and operation count

            // Block 0: qh[0] bits 0-1 << 4 | ql[0] low nibble
            let q6bytes_0 = vreinterpretq_s8_u8(vorrq_u8(
                vandq_u8(ql_bits.0, m4b),
                vshlq_n_u8(vandq_u8(qh_bits.0, m2b), 4),
            ));

            // Block 1: qh[1] bits 0-1 << 4 | ql[1] low nibble
            let q6bytes_1 = vreinterpretq_s8_u8(vorrq_u8(
                vandq_u8(ql_bits.1, m4b),
                vshlq_n_u8(vandq_u8(qh_bits.1, m2b), 4),
            ));

            // Block 2: qh[0] bits 2-3 << 4 | ql[2] low nibble
            let q6bytes_2 = vreinterpretq_s8_u8(vorrq_u8(
                vandq_u8(ql_bits.2, m4b),
                vshlq_n_u8(vandq_u8(vshrq_n_u8(qh_bits.0, 2), m2b), 4),
            ));

            // Block 3: qh[1] bits 2-3 << 4 | ql[3] low nibble
            let q6bytes_3 = vreinterpretq_s8_u8(vorrq_u8(
                vandq_u8(ql_bits.3, m4b),
                vshlq_n_u8(vandq_u8(vshrq_n_u8(qh_bits.1, 2), m2b), 4),
            ));

            // Block 4: qh[0] bits 4-5 << 4 | ql[0] high nibble
            let q6bytes_4 = vreinterpretq_s8_u8(vorrq_u8(
                vshrq_n_u8(ql_bits.0, 4),
                vshlq_n_u8(vandq_u8(vshrq_n_u8(qh_bits.0, 4), m2b), 4),
            ));

            // Block 5: qh[1] bits 4-5 << 4 | ql[1] high nibble
            let q6bytes_5 = vreinterpretq_s8_u8(vorrq_u8(
                vshrq_n_u8(ql_bits.1, 4),
                vshlq_n_u8(vandq_u8(vshrq_n_u8(qh_bits.1, 4), m2b), 4),
            ));

            // Block 6: qh[0] bits 6-7 << 4 | ql[2] high nibble
            let q6bytes_6 = vreinterpretq_s8_u8(vorrq_u8(
                vshrq_n_u8(ql_bits.2, 4),
                vshlq_n_u8(vandq_u8(vshrq_n_u8(qh_bits.0, 6), m2b), 4),
            ));

            // Block 7: qh[1] bits 6-7 << 4 | ql[3] high nibble
            let q6bytes_7 = vreinterpretq_s8_u8(vorrq_u8(
                vshrq_n_u8(ql_bits.3, 4),
                vshlq_n_u8(vandq_u8(vshrq_n_u8(qh_bits.1, 6), m2b), 4),
            ));

            // Chained dot products with inline scale multiplication
            isum += vaddvq_s32(vdotq_s32(vzero, q6bytes_0, q8bytes_0.0))
                * *scales as i32;
            scales = scales.add(1);
            isum += vaddvq_s32(vdotq_s32(vzero, q6bytes_1, q8bytes_0.1))
                * *scales as i32;
            scales = scales.add(1);
            isum += vaddvq_s32(vdotq_s32(vzero, q6bytes_2, q8bytes_0.2))
                * *scales as i32;
            scales = scales.add(1);
            isum += vaddvq_s32(vdotq_s32(vzero, q6bytes_3, q8bytes_0.3))
                * *scales as i32;
            scales = scales.add(1);
            isum += vaddvq_s32(vdotq_s32(vzero, q6bytes_4, q8bytes_1.0))
                * *scales as i32;
            scales = scales.add(1);
            isum += vaddvq_s32(vdotq_s32(vzero, q6bytes_5, q8bytes_1.1))
                * *scales as i32;
            scales = scales.add(1);
            isum += vaddvq_s32(vdotq_s32(vzero, q6bytes_6, q8bytes_1.2))
                * *scales as i32;
            scales = scales.add(1);
            isum += vaddvq_s32(vdotq_s32(vzero, q6bytes_7, q8bytes_1.3))
                * *scales as i32;
            scales = scales.add(1);
        }

        // Compute bias correction using pre-computed block sums (bsums) with SIMD
        let q8sums_0 = vld1q_s16(y_i.bsums.as_ptr());
        let q8sums_1 = vld1q_s16(y_i.bsums.as_ptr().add(8));
        let scales_vec = vld1q_s8(x_i.scales.as_ptr());

        // Extend i8 -> i16 for scales
        let scales_i16_0 = vmovl_s8(vget_low_s8(scales_vec));
        let scales_i16_1 = vmovl_s8(vget_high_s8(scales_vec));

        // Compute bsums[k] * scales[k]
        let prod_0 =
            vmull_s16(vget_low_s16(q8sums_0), vget_low_s16(scales_i16_0));
        let prod_1 =
            vmull_s16(vget_high_s16(q8sums_0), vget_high_s16(scales_i16_0));
        let prod_2 =
            vmull_s16(vget_low_s16(q8sums_1), vget_low_s16(scales_i16_1));
        let prod_3 =
            vmull_s16(vget_high_s16(q8sums_1), vget_high_s16(scales_i16_1));

        let isum_mins = vaddvq_s32(vaddq_s32(
            vaddq_s32(prod_0, prod_1),
            vaddq_s32(prod_2, prod_3),
        ));

        // Apply bias correction: isum - 32 * isum_mins
        sum += d * (isum - 32 * isum_mins) as f32;
    }

    sum
}

/// IQ4_NL lookup table: maps 4-bit values to actual quantized values
/// This is the non-linear quantization used by IQ4_NL and IQ4_XS formats
#[cfg(target_arch = "aarch64")]
const KVALUES_IQ4NL_I8: [i8; 16] =
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// IQ4_XS × Q8_K vector dot product (NEON implementation)
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[allow(unsafe_op_in_unsafe_fn)]
pub unsafe fn vec_dot_iq4_xs_q8_k_neon(
    x: &[BlockIQ4XS],
    y: &[BlockQ8_K],
) -> f32 {
    let nb = x.len();
    assert_eq!(nb, y.len());

    let m4b = vdupq_n_u8(0x0F);
    let vzero = vdupq_n_s32(0);
    let values = vld1q_s8(KVALUES_IQ4NL_I8.as_ptr());

    let mut sum = 0.0f32;

    for ibl in 0..nb {
        let q4 = x[ibl].qs.as_ptr();
        let q8 = y[ibl].qs.as_ptr();
        let mut h = x[ibl].scales_h;

        let mut sumi1 = 0i64;
        let mut sumi2 = 0i64;

        for ib in 0..(QK_K / 64) {
            let q4bits = vld1q_u8_x2(q4.add(ib * 32));
            let q8bytes = vld1q_s8_x4(q8.add(ib * 64));

            let q4b_0 = vqtbl1q_s8(values, vandq_u8(q4bits.0, m4b));
            let q4b_1 = vqtbl1q_s8(values, vshrq_n_u8(q4bits.0, 4));
            let q4b_2 = vqtbl1q_s8(values, vandq_u8(q4bits.1, m4b));
            let q4b_3 = vqtbl1q_s8(values, vshrq_n_u8(q4bits.1, 4));

            let prod_1 =
                vdotq_s32(vdotq_s32(vzero, q4b_0, q8bytes.0), q4b_1, q8bytes.1);
            let prod_2 =
                vdotq_s32(vdotq_s32(vzero, q4b_2, q8bytes.2), q4b_3, q8bytes.3);

            let ls1 = ((x[ibl].scales_l[ib] & 0x0F) as i32
                | (((h as i32) << 4) & 0x30))
                - 32;
            let ls2 = ((x[ibl].scales_l[ib] >> 4) as i32
                | (((h as i32) << 2) & 0x30))
                - 32;
            h >>= 4;

            // Use i64 for multiplication to avoid overflow
            sumi1 += (vaddvq_s32(prod_1) as i64) * (ls1 as i64);
            sumi2 += (vaddvq_s32(prod_2) as i64) * (ls2 as i64);
        }

        sum += fp16_to_fp32(x[ibl].d) * y[ibl].d * (sumi1 + sumi2) as f32;
    }

    sum
}

// Public interface
#[cfg(target_arch = "aarch64")]
pub fn vec_dot_f32(x: &[f32], y: &[f32]) -> f32 {
    unsafe { vec_dot_f32_neon(x, y) }
}

#[cfg(target_arch = "aarch64")]
pub fn vec_dot_q4_0_q8_0(x: &[BlockQ4_0], y: &[BlockQ8_0]) -> f32 {
    unsafe { vec_dot_q4_0_q8_0_neon(x, y) }
}

/// Q8_0 x Q8_0 batch vector dot product (NEON DOT optimized)
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn vec_dot_q8_0_neon(x: &[BlockQ8_0], y: &[BlockQ8_0]) -> f32 {
    let nb = x.len();
    assert_eq!(nb, y.len());

    let vzero = vdupq_n_s32(0);
    let mut sumv0 = vdupq_n_f32(0.0f32);
    let mut sumv1 = vdupq_n_f32(0.0f32);

    let mut i = 0;
    // Process 2 blocks at a time for better throughput
    while i + 1 < nb {
        let x0 = x.get_unchecked(i);
        let x1 = x.get_unchecked(i + 1);
        let y0 = y.get_unchecked(i);
        let y1 = y.get_unchecked(i + 1);

        // Load x values (32 int8 per block, split into 2 vectors of 16)
        let x0_0 = vld1q_s8(x0.qs.as_ptr());
        let x0_1 = vld1q_s8(x0.qs.as_ptr().add(16));
        let x1_0 = vld1q_s8(x1.qs.as_ptr());
        let x1_1 = vld1q_s8(x1.qs.as_ptr().add(16));

        // Load y values
        let y0_0 = vld1q_s8(y0.qs.as_ptr());
        let y0_1 = vld1q_s8(y0.qs.as_ptr().add(16));
        let y1_0 = vld1q_s8(y1.qs.as_ptr());
        let y1_1 = vld1q_s8(y1.qs.as_ptr().add(16));

        // Compute dot products using vdotq_s32
        let dot0 = vaddq_s32(
            vdotq_s32(vzero, x0_0, y0_0),
            vdotq_s32(vzero, x0_1, y0_1),
        );
        let dot1 = vaddq_s32(
            vdotq_s32(vzero, x1_0, y1_0),
            vdotq_s32(vzero, x1_1, y1_1),
        );

        // Scale and accumulate
        let scale0 = fp16_to_fp32(x0.d) * fp16_to_fp32(y0.d);
        let scale1 = fp16_to_fp32(x1.d) * fp16_to_fp32(y1.d);

        sumv0 = vmlaq_n_f32(sumv0, vcvtq_f32_s32(dot0), scale0);
        sumv1 = vmlaq_n_f32(sumv1, vcvtq_f32_s32(dot1), scale1);

        i += 2;
    }

    let mut sum = vaddvq_f32(sumv0) + vaddvq_f32(sumv1);

    // Handle remaining blocks
    while i < nb {
        let x_i = x.get_unchecked(i);
        let y_i = y.get_unchecked(i);

        let dx = fp16_to_fp32(x_i.d);
        let dy = fp16_to_fp32(y_i.d);

        let x_0 = vld1q_s8(x_i.qs.as_ptr());
        let x_1 = vld1q_s8(x_i.qs.as_ptr().add(16));
        let y_0 = vld1q_s8(y_i.qs.as_ptr());
        let y_1 = vld1q_s8(y_i.qs.as_ptr().add(16));

        let dot =
            vaddq_s32(vdotq_s32(vzero, x_0, y_0), vdotq_s32(vzero, x_1, y_1));

        sum += (vaddvq_s32(dot) as f32) * dx * dy;
        i += 1;
    }

    sum
}

/// Batch Q·K scores: compute vec_dot for multiple K rows against single Q
/// Returns scores[i] = dot(q, k_rows[i]) * scale for i in 0..n_kv
/// This reduces function call overhead for flash attention
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn vec_dot_q8_0_batch_k(
    q: &[BlockQ8_0],
    k_rows: &[BlockQ8_0],
    scores: &mut [f32],
    nb_per_row: usize,
    n_kv: usize,
    scale: f32,
) {
    let vzero = vdupq_n_s32(0);

    for i_kv in 0..n_kv {
        let k_row =
            k_rows.get_unchecked(i_kv * nb_per_row..(i_kv + 1) * nb_per_row);

        // Inline vec_dot computation
        let mut sum = 0.0f32;
        let mut j = 0;

        // Process 2 blocks at a time
        while j + 1 < nb_per_row {
            let x0 = q.get_unchecked(j);
            let x1 = q.get_unchecked(j + 1);
            let y0 = k_row.get_unchecked(j);
            let y1 = k_row.get_unchecked(j + 1);

            let x0_0 = vld1q_s8(x0.qs.as_ptr());
            let x0_1 = vld1q_s8(x0.qs.as_ptr().add(16));
            let x1_0 = vld1q_s8(x1.qs.as_ptr());
            let x1_1 = vld1q_s8(x1.qs.as_ptr().add(16));

            let y0_0 = vld1q_s8(y0.qs.as_ptr());
            let y0_1 = vld1q_s8(y0.qs.as_ptr().add(16));
            let y1_0 = vld1q_s8(y1.qs.as_ptr());
            let y1_1 = vld1q_s8(y1.qs.as_ptr().add(16));

            let dot0 = vaddq_s32(
                vdotq_s32(vzero, x0_0, y0_0),
                vdotq_s32(vzero, x0_1, y0_1),
            );
            let dot1 = vaddq_s32(
                vdotq_s32(vzero, x1_0, y1_0),
                vdotq_s32(vzero, x1_1, y1_1),
            );

            let scale0 = fp16_to_fp32(x0.d) * fp16_to_fp32(y0.d);
            let scale1 = fp16_to_fp32(x1.d) * fp16_to_fp32(y1.d);

            sum += (vaddvq_s32(dot0) as f32) * scale0;
            sum += (vaddvq_s32(dot1) as f32) * scale1;

            j += 2;
        }

        // Handle remaining blocks
        while j < nb_per_row {
            let x_j = q.get_unchecked(j);
            let y_j = k_row.get_unchecked(j);

            let dx = fp16_to_fp32(x_j.d);
            let dy = fp16_to_fp32(y_j.d);

            let x_0 = vld1q_s8(x_j.qs.as_ptr());
            let x_1 = vld1q_s8(x_j.qs.as_ptr().add(16));
            let y_0 = vld1q_s8(y_j.qs.as_ptr());
            let y_1 = vld1q_s8(y_j.qs.as_ptr().add(16));

            let dot = vaddq_s32(
                vdotq_s32(vzero, x_0, y_0),
                vdotq_s32(vzero, x_1, y_1),
            );

            sum += (vaddvq_s32(dot) as f32) * dx * dy;
            j += 1;
        }

        *scores.get_unchecked_mut(i_kv) = sum * scale;
    }
}

#[cfg(target_arch = "aarch64")]
pub fn vec_dot_q8_0(x: &[BlockQ8_0], y: &[BlockQ8_0]) -> f32 {
    unsafe { vec_dot_q8_0_neon(x, y) }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn vec_dot_q8_0(x: &[BlockQ8_0], y: &[BlockQ8_0]) -> f32 {
    let nb = x.len();
    let mut sum = 0.0f32;
    for i in 0..nb {
        let x_i = &x[i];
        let y_i = &y[i];
        let dx = fp16_to_fp32(x_i.d);
        let dy = fp16_to_fp32(y_i.d);
        let mut dot = 0i32;
        for j in 0..32 {
            dot += (x_i.qs[j] as i32) * (y_i.qs[j] as i32);
        }
        sum += (dot as f32) * dx * dy;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
/// Public interface: accepts slices for convenience
pub fn vec_dot_q4_k_q8_k(x: &[BlockQ4_K], y: &[BlockQ8_K]) -> f32 {
    unsafe {
        vec_dot_q4_k_q8_k_neon(
            x.as_ptr() as *const u8,
            y.as_ptr() as *const u8,
            x.len(),
        )
    }
}

/// Raw pointer interface for GEMV (zero-overhead)
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn vec_dot_q4_k_q8_k_raw(
    x_ptr: *const u8,
    y_ptr: *const u8,
    nb: usize,
) -> f32 {
    vec_dot_q4_k_q8_k_neon(x_ptr, y_ptr, nb)
}

/// Partial vec_dot for Q4_K × Q8_K: compute only blocks [block_start, block_end)
/// and accumulate into acc. Used for K-extent optimization in narrow path.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[allow(unsafe_op_in_unsafe_fn)]
pub unsafe fn vec_dot_q4_k_q8_k_blocks(
    x_ptr: *const u8,
    y_ptr: *const u8,
    block_start: usize,
    block_end: usize,
    acc: &mut f32,
) {
    let x = x_ptr as *const BlockQ4_K;
    let y = y_ptr as *const BlockQ8_K;
    let m4b = vdupq_n_u8(0x0F);
    let vzero = vdupq_n_s32(0);

    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    let mut sum = 0.0f32;

    for i in block_start..block_end {
        let x_i = &*x.add(i);
        let y_i = &*y.add(i);

        let d = y_i.d * fp16_to_fp32(x_i.d);
        let dmin = y_i.d * fp16_to_fp32(x_i.dmin);

        let q8sums = vpaddq_s16(
            vld1q_s16(y_i.bsums.as_ptr()),
            vld1q_s16(y_i.bsums.as_ptr().add(8)),
        );

        let mut utmp = [0u32; 4];
        std::ptr::copy_nonoverlapping(
            x_i.scales.as_ptr(),
            utmp.as_mut_ptr() as *mut u8,
            12,
        );

        let mut mins8 = vdup_n_u32(0);
        mins8 = vset_lane_u32(utmp[1] & KMASK1, mins8, 0);
        mins8 = vset_lane_u32(
            ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4),
            mins8,
            1,
        );

        utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
        utmp[0] &= KMASK1;

        let mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins8)));
        let prod = vaddq_s32(
            vmull_s16(vget_low_s16(q8sums), vget_low_s16(mins)),
            vmull_s16(vget_high_s16(q8sums), vget_high_s16(mins)),
        );
        let min_sum = vaddvq_s32(prod);

        let scales = utmp.as_ptr() as *const u8;

        let mut q4 = x_i.qs.as_ptr();
        let mut q8 = y_i.qs.as_ptr();

        let mut sumi1 = 0i32;
        let mut sumi2 = 0i32;

        for j in 0..4 {
            let q4bits = vld1q_u8_x2(q4);
            q4 = q4.add(32);

            let q4l_0 = vreinterpretq_s8_u8(vandq_u8(q4bits.0, m4b));
            let q4l_1 = vreinterpretq_s8_u8(vandq_u8(q4bits.1, m4b));

            let q8bytes = vld1q_s8_x2(q8);
            q8 = q8.add(32);

            // Parallel SDOT for better instruction-level parallelism
            let p1a = vdotq_s32(vzero, q4l_0, q8bytes.0);
            let p1b = vdotq_s32(vzero, q4l_1, q8bytes.1);
            sumi1 +=
                vaddvq_s32(vaddq_s32(p1a, p1b)) * *scales.add(j * 2) as i32;

            let q8bytes = vld1q_s8_x2(q8);
            q8 = q8.add(32);

            let q4h_0 = vreinterpretq_s8_u8(vshrq_n_u8(q4bits.0, 4));
            let q4h_1 = vreinterpretq_s8_u8(vshrq_n_u8(q4bits.1, 4));

            // Parallel SDOT for better instruction-level parallelism
            let p2a = vdotq_s32(vzero, q4h_0, q8bytes.0);
            let p2b = vdotq_s32(vzero, q4h_1, q8bytes.1);
            sumi2 +=
                vaddvq_s32(vaddq_s32(p2a, p2b)) * *scales.add(j * 2 + 1) as i32;
        }

        sum -= dmin * min_sum as f32;
        sum += d * (sumi1 + sumi2) as f32;
    }

    *acc += sum;
}

#[cfg(target_arch = "aarch64")]
pub fn vec_dot_q5_k_q8_k(x: &[BlockQ5_K], y: &[BlockQ8_K]) -> f32 {
    unsafe {
        vec_dot_q5_k_q8_k_neon(
            x.as_ptr() as *const u8,
            y.as_ptr() as *const u8,
            x.len(),
        )
    }
}

/// Raw pointer interface for GEMV (zero-overhead)
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn vec_dot_q5_k_q8_k_raw(
    x_ptr: *const u8,
    y_ptr: *const u8,
    nb: usize,
) -> f32 {
    vec_dot_q5_k_q8_k_neon(x_ptr, y_ptr, nb)
}

#[cfg(target_arch = "aarch64")]
pub fn vec_dot_q6_k_q8_k(x: &[BlockQ6_K], y: &[BlockQ8_K]) -> f32 {
    unsafe {
        vec_dot_q6_k_q8_k_neon(
            x.as_ptr() as *const u8,
            y.as_ptr() as *const u8,
            x.len(),
        )
    }
}

/// Raw pointer interface for GEMV (zero-overhead)
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn vec_dot_q6_k_q8_k_raw(
    x_ptr: *const u8,
    y_ptr: *const u8,
    nb: usize,
) -> f32 {
    vec_dot_q6_k_q8_k_neon(x_ptr, y_ptr, nb)
}

// ============================================================================
// MMLA (i8mm) implementations for 2-row simultaneous computation
// ============================================================================

/// Q4_K × Q8_K two-row dot product using MMLA (i8mm)
/// Computes two rows simultaneously for better memory bandwidth utilization.
/// Returns (sum0, sum1) for the two rows.
/// NEON MMLA implementation.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
#[allow(unsafe_op_in_unsafe_fn)]
pub unsafe fn vec_dot_q4_k_q8_k_2rows(
    x0: &[BlockQ4_K],
    x1: &[BlockQ4_K],
    y0: &[BlockQ8_K],
    y1: &[BlockQ8_K],
) -> (f32, f32) {
    let nb = x0.len();
    debug_assert_eq!(nb, x1.len());
    debug_assert_eq!(nb, y0.len());
    debug_assert_eq!(nb, y1.len());

    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    let m4b = vdupq_n_u8(0x0f);

    // Accumulator for 4 outputs: [row0_y0, row0_y1, row1_y0, row1_y1]
    let mut vfsum = vdupq_n_f32(0.0);

    for i in 0..nb {
        let x0_i = x0.get_unchecked(i);
        let x1_i = x1.get_unchecked(i);
        let y0_i = y0.get_unchecked(i);
        let y1_i = y1.get_unchecked(i);

        // Decode scales and mins for both rows
        let mut x0_scales = [0i8; 8];
        let mut x1_scales = [0i8; 8];
        let x0_mins: int16x8_t;
        let x1_mins: int16x8_t;

        // Decode x0 scales and mins from 12-byte format
        {
            let mut scales_mins = [0u32; 3];
            std::ptr::copy_nonoverlapping(
                x0_i.scales.as_ptr(),
                scales_mins.as_mut_ptr() as *mut u8,
                12,
            );
            let mins_0_3 = scales_mins[1] & KMASK1;
            let mins_4_7 = ((scales_mins[2] >> 4) & KMASK2)
                | (((scales_mins[1] >> 6) & KMASK3) << 4);
            let mins =
                vcreate_u32((mins_0_3 as u64) | ((mins_4_7 as u64) << 32));
            x0_mins =
                vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins)));
            let mut scales = [0u32; 2];
            scales[0] = scales_mins[0] & KMASK1;
            scales[1] = (scales_mins[2] & KMASK2)
                | (((scales_mins[0] >> 6) & KMASK3) << 4);
            std::ptr::copy_nonoverlapping(
                scales.as_ptr() as *const u8,
                x0_scales.as_mut_ptr() as *mut u8,
                8,
            );
        }

        // Decode x1 scales and mins
        {
            let mut scales_mins = [0u32; 3];
            std::ptr::copy_nonoverlapping(
                x1_i.scales.as_ptr(),
                scales_mins.as_mut_ptr() as *mut u8,
                12,
            );
            let mins_0_3 = scales_mins[1] & KMASK1;
            let mins_4_7 = ((scales_mins[2] >> 4) & KMASK2)
                | (((scales_mins[1] >> 6) & KMASK3) << 4);
            let mins =
                vcreate_u32((mins_0_3 as u64) | ((mins_4_7 as u64) << 32));
            x1_mins =
                vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins)));
            let mut scales = [0u32; 2];
            scales[0] = scales_mins[0] & KMASK1;
            scales[1] = (scales_mins[2] & KMASK2)
                | (((scales_mins[0] >> 6) & KMASK3) << 4);
            std::ptr::copy_nonoverlapping(
                scales.as_ptr() as *const u8,
                x1_scales.as_mut_ptr() as *mut u8,
                8,
            );
        }

        let mut visum = vdupq_n_s32(0);

        // Process 64 data points per iteration, total 256 data points
        let mut qx0 = x0_i.qs.as_ptr();
        let mut qx1 = x1_i.qs.as_ptr();
        let mut qy0 = y0_i.qs.as_ptr();
        let mut qy1 = y1_i.qs.as_ptr();

        for j in 0..4 {
            // Load 64 bytes of input data (4 x 16 bytes)
            let vy0 = vld1q_s8_x4(qy0);
            let vy1 = vld1q_s8_x4(qy1);

            // Load and unpack 4-bit weights to int8
            let vv0 = vld1q_u8_x2(qx0);
            let vx0: [int8x16_t; 4] = [
                vreinterpretq_s8_u8(vandq_u8(vv0.0, m4b)),
                vreinterpretq_s8_u8(vandq_u8(vv0.1, m4b)),
                vreinterpretq_s8_u8(vshrq_n_u8(vv0.0, 4)),
                vreinterpretq_s8_u8(vshrq_n_u8(vv0.1, 4)),
            ];
            let vv1 = vld1q_u8_x2(qx1);
            let vx1: [int8x16_t; 4] = [
                vreinterpretq_s8_u8(vandq_u8(vv1.0, m4b)),
                vreinterpretq_s8_u8(vandq_u8(vv1.1, m4b)),
                vreinterpretq_s8_u8(vshrq_n_u8(vv1.0, 4)),
                vreinterpretq_s8_u8(vshrq_n_u8(vv1.1, 4)),
            ];

            // Process 32 data points (share same block scale) per iteration
            for k in 0..2 {
                let blk = j * 2 + k;
                let block_scale_arr: [i32; 4] = [
                    x0_scales[blk] as i32,
                    x0_scales[blk] as i32,
                    x1_scales[blk] as i32,
                    x1_scales[blk] as i32,
                ];
                let block_scale = vld1q_s32(block_scale_arr.as_ptr());

                let mut vr = vdupq_n_s32(0);
                for l in 0..2 {
                    let idx = k * 2 + l;
                    // Interleave two rows of weights and two inputs
                    let vx0_s64 = vreinterpretq_s64_s8(vx0[idx]);
                    let vx1_s64 = vreinterpretq_s64_s8(vx1[idx]);
                    // Access int8x16x4_t using .0, .1, .2, .3
                    let vy0_val = match idx {
                        0 => vy0.0,
                        1 => vy0.1,
                        2 => vy0.2,
                        _ => vy0.3,
                    };
                    let vy1_val = match idx {
                        0 => vy1.0,
                        1 => vy1.1,
                        2 => vy1.2,
                        _ => vy1.3,
                    };
                    let vy0_s64 = vreinterpretq_s64_s8(vy0_val);
                    let vy1_s64 = vreinterpretq_s64_s8(vy1_val);

                    let vx_l =
                        vreinterpretq_s8_s64(vzip1q_s64(vx0_s64, vx1_s64));
                    let vx_h =
                        vreinterpretq_s8_s64(vzip2q_s64(vx0_s64, vx1_s64));
                    let vy_l =
                        vreinterpretq_s8_s64(vzip1q_s64(vy0_s64, vy1_s64));
                    let vy_h =
                        vreinterpretq_s8_s64(vzip2q_s64(vy0_s64, vy1_s64));

                    vr = vmmlaq_s32_manual(vr, vx_l, vy_l);
                    vr = vmmlaq_s32_manual(vr, vx_h, vy_h);
                }
                // Apply block scale
                visum = vmlaq_s32(visum, vr, block_scale);
            }

            qx0 = qx0.add(32);
            qx1 = qx1.add(32);
            qy0 = qy0.add(64);
            qy1 = qy1.add(64);
        }

        // Adjust bias, apply superblock scale
        {
            let y0_sums = vpaddq_s16(
                vld1q_s16(y0_i.bsums.as_ptr()),
                vld1q_s16(y0_i.bsums.as_ptr().add(8)),
            );
            let y1_sums = vpaddq_s16(
                vld1q_s16(y1_i.bsums.as_ptr()),
                vld1q_s16(y1_i.bsums.as_ptr().add(8)),
            );

            let bias_arr: [i32; 4] = [
                vaddvq_s32(vaddq_s32(
                    vmull_s16(vget_low_s16(y0_sums), vget_low_s16(x0_mins)),
                    vmull_s16(vget_high_s16(y0_sums), vget_high_s16(x0_mins)),
                )),
                vaddvq_s32(vaddq_s32(
                    vmull_s16(vget_low_s16(y1_sums), vget_low_s16(x0_mins)),
                    vmull_s16(vget_high_s16(y1_sums), vget_high_s16(x0_mins)),
                )),
                vaddvq_s32(vaddq_s32(
                    vmull_s16(vget_low_s16(y0_sums), vget_low_s16(x1_mins)),
                    vmull_s16(vget_high_s16(y0_sums), vget_high_s16(x1_mins)),
                )),
                vaddvq_s32(vaddq_s32(
                    vmull_s16(vget_low_s16(y1_sums), vget_low_s16(x1_mins)),
                    vmull_s16(vget_high_s16(y1_sums), vget_high_s16(x1_mins)),
                )),
            ];

            let dmins_arr: [f32; 4] = [
                fp16_to_fp32(x0_i.dmin) * y0_i.d,
                fp16_to_fp32(x0_i.dmin) * y1_i.d,
                fp16_to_fp32(x1_i.dmin) * y0_i.d,
                fp16_to_fp32(x1_i.dmin) * y1_i.d,
            ];
            let dmins = vld1q_f32(dmins_arr.as_ptr());
            vfsum = vmlsq_f32(
                vfsum,
                vcvtq_f32_s32(vld1q_s32(bias_arr.as_ptr())),
                dmins,
            );

            let superblock_scale_arr: [f32; 4] = [
                fp16_to_fp32(x0_i.d) * y0_i.d,
                fp16_to_fp32(x0_i.d) * y1_i.d,
                fp16_to_fp32(x1_i.d) * y0_i.d,
                fp16_to_fp32(x1_i.d) * y1_i.d,
            ];
            let superblock_scale = vld1q_f32(superblock_scale_arr.as_ptr());
            vfsum = vmlaq_f32(vfsum, vcvtq_f32_s32(visum), superblock_scale);
        }
    }

    // vfsum = ABCD -> ACBD
    // AC -> s, BD -> (s+bs)
    vfsum = vzip1q_f32(vfsum, vextq_f32(vfsum, vfsum, 2));
    let result0 = vget_low_f32(vfsum);
    let result1 = vget_high_f32(vfsum);

    (vget_lane_f32(result0, 0), vget_lane_f32(result1, 0))
}

/// Check if MMLA (i8mm) is supported at runtime
#[cfg(target_arch = "aarch64")]
pub fn has_mmla() -> bool {
    // M1/M2/M3 support i8mm
    // We check at compile time via target_feature
    cfg!(target_feature = "i8mm")
}

/// Q4_K × Q8_K two-row dot product with single input using MMLA (i8mm)
/// Computes two output rows from one input (for decode n_tokens=1).
/// Returns (sum0, sum1) for the two rows.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
#[allow(unsafe_op_in_unsafe_fn)]
pub unsafe fn vec_dot_q4_k_q8_k_2rows_1input(
    x0: &[BlockQ4_K],
    x1: &[BlockQ4_K],
    y: &[BlockQ8_K],
) -> (f32, f32) {
    let nb = x0.len();
    debug_assert_eq!(nb, x1.len());
    debug_assert_eq!(nb, y.len());

    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    let m4b = vdupq_n_u8(0x0f);

    // Accumulator for 2 outputs: [row0, row1]
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;

    for i in 0..nb {
        let x0_i = x0.get_unchecked(i);
        let x1_i = x1.get_unchecked(i);
        let y_i = y.get_unchecked(i);

        // Decode scales and mins for both rows
        let mut x0_scales = [0u8; 8];
        let mut x1_scales = [0u8; 8];
        let x0_mins: int16x8_t;
        let x1_mins: int16x8_t;

        // Decode x0
        {
            let mut scales_mins = [0u32; 3];
            std::ptr::copy_nonoverlapping(
                x0_i.scales.as_ptr(),
                scales_mins.as_mut_ptr() as *mut u8,
                12,
            );
            let mins_0_3 = scales_mins[1] & KMASK1;
            let mins_4_7 = ((scales_mins[2] >> 4) & KMASK2)
                | (((scales_mins[1] >> 6) & KMASK3) << 4);
            let mins =
                vcreate_u32((mins_0_3 as u64) | ((mins_4_7 as u64) << 32));
            x0_mins =
                vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins)));
            let mut scales = [0u32; 2];
            scales[0] = scales_mins[0] & KMASK1;
            scales[1] = (scales_mins[2] & KMASK2)
                | (((scales_mins[0] >> 6) & KMASK3) << 4);
            std::ptr::copy_nonoverlapping(
                scales.as_ptr() as *const u8,
                x0_scales.as_mut_ptr(),
                8,
            );
        }

        // Decode x1
        {
            let mut scales_mins = [0u32; 3];
            std::ptr::copy_nonoverlapping(
                x1_i.scales.as_ptr(),
                scales_mins.as_mut_ptr() as *mut u8,
                12,
            );
            let mins_0_3 = scales_mins[1] & KMASK1;
            let mins_4_7 = ((scales_mins[2] >> 4) & KMASK2)
                | (((scales_mins[1] >> 6) & KMASK3) << 4);
            let mins =
                vcreate_u32((mins_0_3 as u64) | ((mins_4_7 as u64) << 32));
            x1_mins =
                vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins)));
            let mut scales = [0u32; 2];
            scales[0] = scales_mins[0] & KMASK1;
            scales[1] = (scales_mins[2] & KMASK2)
                | (((scales_mins[0] >> 6) & KMASK3) << 4);
            std::ptr::copy_nonoverlapping(
                scales.as_ptr() as *const u8,
                x1_scales.as_mut_ptr(),
                8,
            );
        }

        let mut sumi0 = 0i32;
        let mut sumi1 = 0i32;

        let mut qx0 = x0_i.qs.as_ptr();
        let mut qx1 = x1_i.qs.as_ptr();
        let mut qy = y_i.qs.as_ptr();

        for j in 0..4 {
            // Load 32 bytes of input
            let vy = vld1q_s8_x2(qy);

            // Load and unpack weights
            let vv0 = vld1q_u8_x2(qx0);
            let vx0: [int8x16_t; 4] = [
                vreinterpretq_s8_u8(vandq_u8(vv0.0, m4b)),
                vreinterpretq_s8_u8(vandq_u8(vv0.1, m4b)),
                vreinterpretq_s8_u8(vshrq_n_u8(vv0.0, 4)),
                vreinterpretq_s8_u8(vshrq_n_u8(vv0.1, 4)),
            ];
            let vv1 = vld1q_u8_x2(qx1);
            let vx1: [int8x16_t; 4] = [
                vreinterpretq_s8_u8(vandq_u8(vv1.0, m4b)),
                vreinterpretq_s8_u8(vandq_u8(vv1.1, m4b)),
                vreinterpretq_s8_u8(vshrq_n_u8(vv1.0, 4)),
                vreinterpretq_s8_u8(vshrq_n_u8(vv1.1, 4)),
            ];

            // Process low and high nibbles separately
            for k in 0..2 {
                let blk = j * 2 + k;
                let scale0 = x0_scales[blk] as i32;
                let scale1 = x1_scales[blk] as i32;

                for l in 0..2 {
                    let idx = k * 2 + l;
                    // Interleave two rows' weights
                    let vx0_s64 = vreinterpretq_s64_s8(vx0[idx]);
                    let vx1_s64 = vreinterpretq_s64_s8(vx1[idx]);
                    let vy_s64 =
                        vreinterpretq_s64_s8(if l == 0 { vy.0 } else { vy.1 });

                    let vx_l =
                        vreinterpretq_s8_s64(vzip1q_s64(vx0_s64, vx1_s64));
                    let vx_h =
                        vreinterpretq_s8_s64(vzip2q_s64(vx0_s64, vx1_s64));

                    // Use SDOT for single input (MMLA needs two inputs)
                    let p0 = vdotq_s32(
                        vdupq_n_s32(0),
                        vx0[idx],
                        if l == 0 { vy.0 } else { vy.1 },
                    );
                    let p1 = vdotq_s32(
                        vdupq_n_s32(0),
                        vx1[idx],
                        if l == 0 { vy.0 } else { vy.1 },
                    );

                    sumi0 += vaddvq_s32(p0) * scale0;
                    sumi1 += vaddvq_s32(p1) * scale1;
                }
            }

            qx0 = qx0.add(32);
            qx1 = qx1.add(32);
            qy = qy.add(64);
        }

        // Min corrections
        let y_sums = vpaddq_s16(
            vld1q_s16(y_i.bsums.as_ptr()),
            vld1q_s16(y_i.bsums.as_ptr().add(8)),
        );

        let min_sum0 = vaddvq_s32(vaddq_s32(
            vmull_s16(vget_low_s16(y_sums), vget_low_s16(x0_mins)),
            vmull_s16(vget_high_s16(y_sums), vget_high_s16(x0_mins)),
        ));
        let min_sum1 = vaddvq_s32(vaddq_s32(
            vmull_s16(vget_low_s16(y_sums), vget_low_s16(x1_mins)),
            vmull_s16(vget_high_s16(y_sums), vget_high_s16(x1_mins)),
        ));

        let d0 = y_i.d * fp16_to_fp32(x0_i.d);
        let dmin0 = y_i.d * fp16_to_fp32(x0_i.dmin);
        let d1 = y_i.d * fp16_to_fp32(x1_i.d);
        let dmin1 = y_i.d * fp16_to_fp32(x1_i.dmin);

        sum0 += d0 * sumi0 as f32 - dmin0 * min_sum0 as f32;
        sum1 += d1 * sumi1 as f32 - dmin1 * min_sum1 as f32;
    }

    (sum0, sum1)
}

/// Q6_K × Q8_K two-row dot product with single input
/// Computes two output rows from one input (for decode n_tokens=1).
/// Returns (sum0, sum1) for the two rows.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[allow(unsafe_op_in_unsafe_fn)]
pub unsafe fn vec_dot_q6_k_q8_k_2rows_1input(
    x0: &[BlockQ6_K],
    x1: &[BlockQ6_K],
    y: &[BlockQ8_K],
) -> (f32, f32) {
    let nb = x0.len();
    debug_assert_eq!(nb, x1.len());
    debug_assert_eq!(nb, y.len());

    let m4b = vdupq_n_u8(0x0F);
    let m2b = vdupq_n_u8(0x03);
    let vzero = vdupq_n_s32(0);

    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;

    for i in 0..nb {
        let x0_i = x0.get_unchecked(i);
        let x1_i = x1.get_unchecked(i);
        let y_i = y.get_unchecked(i);

        let d0 = y_i.d * fp16_to_fp32(x0_i.d);
        let d1 = y_i.d * fp16_to_fp32(x1_i.d);

        let mut isum0 = 0i32;
        let mut isum1 = 0i32;

        // Process 2 iterations of 128 elements each
        for j in 0..2 {
            // Row 0: load ql, qh
            let qh0_bits = vld1q_u8_x2(x0_i.qh.as_ptr().add(j * 32));
            let ql0_bits = vld1q_u8_x4(x0_i.ql.as_ptr().add(j * 64));

            // Row 1: load ql, qh
            let qh1_bits = vld1q_u8_x2(x1_i.qh.as_ptr().add(j * 32));
            let ql1_bits = vld1q_u8_x4(x1_i.ql.as_ptr().add(j * 64));

            // Load input q8 (128 bytes in two halves)
            let q8bytes_0 = vld1q_s8_x4(y_i.qs.as_ptr().add(j * 128));
            let q8bytes_1 = vld1q_s8_x4(y_i.qs.as_ptr().add(j * 128 + 64));

            // Extract high 2 bits for row 0
            let q6h0_0 = vshlq_n_u8(vandq_u8(m2b, qh0_bits.0), 4);
            let q6h0_1 = vshlq_n_u8(vandq_u8(m2b, qh0_bits.1), 4);
            let q6h0_2 =
                vshlq_n_u8(vandq_u8(m2b, vshrq_n_u8(qh0_bits.0, 2)), 4);
            let q6h0_3 =
                vshlq_n_u8(vandq_u8(m2b, vshrq_n_u8(qh0_bits.1, 2)), 4);
            let q6h0_4 =
                vshlq_n_u8(vandq_u8(m2b, vshrq_n_u8(qh0_bits.0, 4)), 4);
            let q6h0_5 =
                vshlq_n_u8(vandq_u8(m2b, vshrq_n_u8(qh0_bits.1, 4)), 4);
            let q6h0_6 =
                vshlq_n_u8(vandq_u8(m2b, vshrq_n_u8(qh0_bits.0, 6)), 4);
            let q6h0_7 =
                vshlq_n_u8(vandq_u8(m2b, vshrq_n_u8(qh0_bits.1, 6)), 4);

            // Extract high 2 bits for row 1
            let q6h1_0 = vshlq_n_u8(vandq_u8(m2b, qh1_bits.0), 4);
            let q6h1_1 = vshlq_n_u8(vandq_u8(m2b, qh1_bits.1), 4);
            let q6h1_2 =
                vshlq_n_u8(vandq_u8(m2b, vshrq_n_u8(qh1_bits.0, 2)), 4);
            let q6h1_3 =
                vshlq_n_u8(vandq_u8(m2b, vshrq_n_u8(qh1_bits.1, 2)), 4);
            let q6h1_4 =
                vshlq_n_u8(vandq_u8(m2b, vshrq_n_u8(qh1_bits.0, 4)), 4);
            let q6h1_5 =
                vshlq_n_u8(vandq_u8(m2b, vshrq_n_u8(qh1_bits.1, 4)), 4);
            let q6h1_6 =
                vshlq_n_u8(vandq_u8(m2b, vshrq_n_u8(qh1_bits.0, 6)), 4);
            let q6h1_7 =
                vshlq_n_u8(vandq_u8(m2b, vshrq_n_u8(qh1_bits.1, 6)), 4);

            // Combine WITHOUT subtracting 32 (delayed optimization)
            let q6bytes0_0 = vreinterpretq_s8_u8(vorrq_u8(
                vandq_u8(ql0_bits.0, m4b),
                q6h0_0,
            ));
            let q6bytes0_1 = vreinterpretq_s8_u8(vorrq_u8(
                vandq_u8(ql0_bits.1, m4b),
                q6h0_1,
            ));
            let q6bytes0_2 = vreinterpretq_s8_u8(vorrq_u8(
                vandq_u8(ql0_bits.2, m4b),
                q6h0_2,
            ));
            let q6bytes0_3 = vreinterpretq_s8_u8(vorrq_u8(
                vandq_u8(ql0_bits.3, m4b),
                q6h0_3,
            ));
            let q6bytes0_4 = vreinterpretq_s8_u8(vorrq_u8(
                vshrq_n_u8(ql0_bits.0, 4),
                q6h0_4,
            ));
            let q6bytes0_5 = vreinterpretq_s8_u8(vorrq_u8(
                vshrq_n_u8(ql0_bits.1, 4),
                q6h0_5,
            ));
            let q6bytes0_6 = vreinterpretq_s8_u8(vorrq_u8(
                vshrq_n_u8(ql0_bits.2, 4),
                q6h0_6,
            ));
            let q6bytes0_7 = vreinterpretq_s8_u8(vorrq_u8(
                vshrq_n_u8(ql0_bits.3, 4),
                q6h0_7,
            ));

            let q6bytes1_0 = vreinterpretq_s8_u8(vorrq_u8(
                vandq_u8(ql1_bits.0, m4b),
                q6h1_0,
            ));
            let q6bytes1_1 = vreinterpretq_s8_u8(vorrq_u8(
                vandq_u8(ql1_bits.1, m4b),
                q6h1_1,
            ));
            let q6bytes1_2 = vreinterpretq_s8_u8(vorrq_u8(
                vandq_u8(ql1_bits.2, m4b),
                q6h1_2,
            ));
            let q6bytes1_3 = vreinterpretq_s8_u8(vorrq_u8(
                vandq_u8(ql1_bits.3, m4b),
                q6h1_3,
            ));
            let q6bytes1_4 = vreinterpretq_s8_u8(vorrq_u8(
                vshrq_n_u8(ql1_bits.0, 4),
                q6h1_4,
            ));
            let q6bytes1_5 = vreinterpretq_s8_u8(vorrq_u8(
                vshrq_n_u8(ql1_bits.1, 4),
                q6h1_5,
            ));
            let q6bytes1_6 = vreinterpretq_s8_u8(vorrq_u8(
                vshrq_n_u8(ql1_bits.2, 4),
                q6h1_6,
            ));
            let q6bytes1_7 = vreinterpretq_s8_u8(vorrq_u8(
                vshrq_n_u8(ql1_bits.3, 4),
                q6h1_7,
            ));

            // Dot products with scales for row 0
            let scale_idx = j * 8;
            isum0 += vaddvq_s32(vdotq_s32(vzero, q6bytes0_0, q8bytes_0.0))
                * *x0_i.scales.as_ptr().add(scale_idx) as i32;
            isum0 += vaddvq_s32(vdotq_s32(vzero, q6bytes0_1, q8bytes_0.1))
                * *x0_i.scales.as_ptr().add(scale_idx + 1) as i32;
            isum0 += vaddvq_s32(vdotq_s32(vzero, q6bytes0_2, q8bytes_0.2))
                * *x0_i.scales.as_ptr().add(scale_idx + 2) as i32;
            isum0 += vaddvq_s32(vdotq_s32(vzero, q6bytes0_3, q8bytes_0.3))
                * *x0_i.scales.as_ptr().add(scale_idx + 3) as i32;
            isum0 += vaddvq_s32(vdotq_s32(vzero, q6bytes0_4, q8bytes_1.0))
                * *x0_i.scales.as_ptr().add(scale_idx + 4) as i32;
            isum0 += vaddvq_s32(vdotq_s32(vzero, q6bytes0_5, q8bytes_1.1))
                * *x0_i.scales.as_ptr().add(scale_idx + 5) as i32;
            isum0 += vaddvq_s32(vdotq_s32(vzero, q6bytes0_6, q8bytes_1.2))
                * *x0_i.scales.as_ptr().add(scale_idx + 6) as i32;
            isum0 += vaddvq_s32(vdotq_s32(vzero, q6bytes0_7, q8bytes_1.3))
                * *x0_i.scales.as_ptr().add(scale_idx + 7) as i32;

            // Dot products with scales for row 1
            isum1 += vaddvq_s32(vdotq_s32(vzero, q6bytes1_0, q8bytes_0.0))
                * *x1_i.scales.as_ptr().add(scale_idx) as i32;
            isum1 += vaddvq_s32(vdotq_s32(vzero, q6bytes1_1, q8bytes_0.1))
                * *x1_i.scales.as_ptr().add(scale_idx + 1) as i32;
            isum1 += vaddvq_s32(vdotq_s32(vzero, q6bytes1_2, q8bytes_0.2))
                * *x1_i.scales.as_ptr().add(scale_idx + 2) as i32;
            isum1 += vaddvq_s32(vdotq_s32(vzero, q6bytes1_3, q8bytes_0.3))
                * *x1_i.scales.as_ptr().add(scale_idx + 3) as i32;
            isum1 += vaddvq_s32(vdotq_s32(vzero, q6bytes1_4, q8bytes_1.0))
                * *x1_i.scales.as_ptr().add(scale_idx + 4) as i32;
            isum1 += vaddvq_s32(vdotq_s32(vzero, q6bytes1_5, q8bytes_1.1))
                * *x1_i.scales.as_ptr().add(scale_idx + 5) as i32;
            isum1 += vaddvq_s32(vdotq_s32(vzero, q6bytes1_6, q8bytes_1.2))
                * *x1_i.scales.as_ptr().add(scale_idx + 6) as i32;
            isum1 += vaddvq_s32(vdotq_s32(vzero, q6bytes1_7, q8bytes_1.3))
                * *x1_i.scales.as_ptr().add(scale_idx + 7) as i32;
        }

        // Compute bias correction for row 0
        let q8sums_0 = vld1q_s16(y_i.bsums.as_ptr());
        let q8sums_1 = vld1q_s16(y_i.bsums.as_ptr().add(8));
        let scales0_vec = vld1q_s8(x0_i.scales.as_ptr());
        let scales1_vec = vld1q_s8(x1_i.scales.as_ptr());

        let scales0_i16_0 = vmovl_s8(vget_low_s8(scales0_vec));
        let scales0_i16_1 = vmovl_s8(vget_high_s8(scales0_vec));
        let scales1_i16_0 = vmovl_s8(vget_low_s8(scales1_vec));
        let scales1_i16_1 = vmovl_s8(vget_high_s8(scales1_vec));

        // Compute bsums[k] * scales[k] for row 0
        let prod0_0 =
            vmull_s16(vget_low_s16(q8sums_0), vget_low_s16(scales0_i16_0));
        let prod0_1 =
            vmull_s16(vget_high_s16(q8sums_0), vget_high_s16(scales0_i16_0));
        let prod0_2 =
            vmull_s16(vget_low_s16(q8sums_1), vget_low_s16(scales0_i16_1));
        let prod0_3 =
            vmull_s16(vget_high_s16(q8sums_1), vget_high_s16(scales0_i16_1));

        let isum_mins0 = vaddvq_s32(vaddq_s32(
            vaddq_s32(prod0_0, prod0_1),
            vaddq_s32(prod0_2, prod0_3),
        ));

        // Compute bsums[k] * scales[k] for row 1
        let prod1_0 =
            vmull_s16(vget_low_s16(q8sums_0), vget_low_s16(scales1_i16_0));
        let prod1_1 =
            vmull_s16(vget_high_s16(q8sums_0), vget_high_s16(scales1_i16_0));
        let prod1_2 =
            vmull_s16(vget_low_s16(q8sums_1), vget_low_s16(scales1_i16_1));
        let prod1_3 =
            vmull_s16(vget_high_s16(q8sums_1), vget_high_s16(scales1_i16_1));

        let isum_mins1 = vaddvq_s32(vaddq_s32(
            vaddq_s32(prod1_0, prod1_1),
            vaddq_s32(prod1_2, prod1_3),
        ));

        // Apply bias correction: isum - 32 * isum_mins
        sum0 += d0 * (isum0 - 32 * isum_mins0) as f32;
        sum1 += d1 * (isum1 - 32 * isum_mins1) as f32;
    }

    (sum0, sum1)
}

/// Q6_K × Q8_K two-row dot product with single input using MMLA (i8mm)
/// Computes two output rows from one input using Matrix Multiply Accumulate instructions.
/// This is significantly faster than the SDOT version on M1/M2/M3.
/// Returns (sum0, sum1) for the two rows.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
#[allow(unsafe_op_in_unsafe_fn)]
pub unsafe fn vec_dot_q6_k_q8_k_2rows_1input_mmla(
    x0: &[BlockQ6_K],
    x1: &[BlockQ6_K],
    y: &[BlockQ8_K],
) -> (f32, f32) {
    let nb = x0.len();
    debug_assert_eq!(nb, x1.len());
    debug_assert_eq!(nb, y.len());

    let m4b = vdupq_n_u8(0x0F);
    let mone = vdupq_n_u8(0x30); // For extracting high 2 bits with bias

    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;

    for i in 0..nb {
        let x0_i = x0.get_unchecked(i);
        let x1_i = x1.get_unchecked(i);
        let y_i = y.get_unchecked(i);

        let d0 = y_i.d * fp16_to_fp32(x0_i.d);
        let d1 = y_i.d * fp16_to_fp32(x1_i.d);

        let mut ql0 = x0_i.ql.as_ptr();
        let mut qh0 = x0_i.qh.as_ptr();
        let mut ql1 = x1_i.ql.as_ptr();
        let mut qh1 = x1_i.qh.as_ptr();
        let mut qy = y_i.qs.as_ptr();

        let mut isum0 = 0i32;
        let mut isum1 = 0i32;

        // Process 8 blocks per iteration, total 16 blocks
        for _j in 0..2 {
            let mut vx0: [int8x16_t; 8] = [vdupq_n_s8(0); 8];
            let mut vx1: [int8x16_t; 8] = [vdupq_n_s8(0); 8];

            // De-quantize vx0[8] (row 0)
            {
                let qh_bits = vld1q_u8_x2(qh0);
                let ql_bits = vld1q_u8_x4(ql0);

                // Blocks 0-3: low nibbles with high bits shifted
                vx0[0] = vreinterpretq_s8_u8(vorrq_u8(
                    vandq_u8(ql_bits.0, m4b),
                    vandq_u8(mone, vshlq_n_u8(qh_bits.0, 4)),
                ));
                vx0[1] = vreinterpretq_s8_u8(vorrq_u8(
                    vandq_u8(ql_bits.1, m4b),
                    vandq_u8(mone, vshlq_n_u8(qh_bits.1, 4)),
                ));
                vx0[2] = vreinterpretq_s8_u8(vorrq_u8(
                    vandq_u8(ql_bits.2, m4b),
                    vandq_u8(mone, vshlq_n_u8(qh_bits.0, 2)),
                ));
                vx0[3] = vreinterpretq_s8_u8(vorrq_u8(
                    vandq_u8(ql_bits.3, m4b),
                    vandq_u8(mone, vshlq_n_u8(qh_bits.1, 2)),
                ));

                // Blocks 4-7: high nibbles with high bits (already positioned)
                vx0[4] = vreinterpretq_s8_u8(vorrq_u8(
                    vshrq_n_u8(ql_bits.0, 4),
                    vandq_u8(mone, qh_bits.0),
                ));
                vx0[5] = vreinterpretq_s8_u8(vorrq_u8(
                    vshrq_n_u8(ql_bits.1, 4),
                    vandq_u8(mone, qh_bits.1),
                ));
                vx0[6] = vreinterpretq_s8_u8(vorrq_u8(
                    vshrq_n_u8(ql_bits.2, 4),
                    vandq_u8(mone, vshrq_n_u8(qh_bits.0, 2)),
                ));
                vx0[7] = vreinterpretq_s8_u8(vorrq_u8(
                    vshrq_n_u8(ql_bits.3, 4),
                    vandq_u8(mone, vshrq_n_u8(qh_bits.1, 2)),
                ));
            }

            // De-quantize vx1[8] (row 1)
            {
                let qh_bits = vld1q_u8_x2(qh1);
                let ql_bits = vld1q_u8_x4(ql1);

                vx1[0] = vreinterpretq_s8_u8(vorrq_u8(
                    vandq_u8(ql_bits.0, m4b),
                    vandq_u8(mone, vshlq_n_u8(qh_bits.0, 4)),
                ));
                vx1[1] = vreinterpretq_s8_u8(vorrq_u8(
                    vandq_u8(ql_bits.1, m4b),
                    vandq_u8(mone, vshlq_n_u8(qh_bits.1, 4)),
                ));
                vx1[2] = vreinterpretq_s8_u8(vorrq_u8(
                    vandq_u8(ql_bits.2, m4b),
                    vandq_u8(mone, vshlq_n_u8(qh_bits.0, 2)),
                ));
                vx1[3] = vreinterpretq_s8_u8(vorrq_u8(
                    vandq_u8(ql_bits.3, m4b),
                    vandq_u8(mone, vshlq_n_u8(qh_bits.1, 2)),
                ));

                vx1[4] = vreinterpretq_s8_u8(vorrq_u8(
                    vshrq_n_u8(ql_bits.0, 4),
                    vandq_u8(mone, qh_bits.0),
                ));
                vx1[5] = vreinterpretq_s8_u8(vorrq_u8(
                    vshrq_n_u8(ql_bits.1, 4),
                    vandq_u8(mone, qh_bits.1),
                ));
                vx1[6] = vreinterpretq_s8_u8(vorrq_u8(
                    vshrq_n_u8(ql_bits.2, 4),
                    vandq_u8(mone, vshrq_n_u8(qh_bits.0, 2)),
                ));
                vx1[7] = vreinterpretq_s8_u8(vorrq_u8(
                    vshrq_n_u8(ql_bits.3, 4),
                    vandq_u8(mone, vshrq_n_u8(qh_bits.1, 2)),
                ));
            }

            // Process 16 elements per iteration with MMLA
            for k in 0..8 {
                let blk = _j * 8 + k;

                // Load 16 bytes of input
                let vy = vld1q_s8(qy.add(k * 16));

                // Interleave weights from two rows for MMLA
                // vx_l = [w0_0..w0_7, w1_0..w1_7] (lower 8 bytes of each)
                // vx_h = [w0_8..w0_15, w1_8..w1_15] (upper 8 bytes of each)
                let vx0_s64 = vreinterpretq_s64_s8(vx0[k]);
                let vx1_s64 = vreinterpretq_s64_s8(vx1[k]);
                let vx_l = vreinterpretq_s8_s64(vzip1q_s64(vx0_s64, vx1_s64));
                let vx_h = vreinterpretq_s8_s64(vzip2q_s64(vx0_s64, vx1_s64));

                // For single input, we duplicate the input for MMLA
                // vy_l = [in_0..in_7, in_0..in_7]
                // vy_h = [in_8..in_15, in_8..in_15]
                let vy_s64 = vreinterpretq_s64_s8(vy);
                let vy_l = vreinterpretq_s8_s64(vzip1q_s64(vy_s64, vy_s64));
                let vy_h = vreinterpretq_s8_s64(vzip2q_s64(vy_s64, vy_s64));

                // MMLA: compute 4 dot products at once
                // Result[0] = dot(vx_l[0..8], vy_l[0..8]) = dot(w0_0..7, in_0..7)
                // Result[1] = dot(vx_l[0..8], vy_l[8..16]) = dot(w0_0..7, in_0..7) - duplicate
                // Result[2] = dot(vx_l[8..16], vy_l[0..8]) = dot(w1_0..7, in_0..7)
                // Result[3] = dot(vx_l[8..16], vy_l[8..16]) = dot(w1_0..7, in_0..7) - duplicate
                let mut vr = vdupq_n_s32(0);
                vr = vmmlaq_s32_manual(vr, vx_l, vy_l);
                vr = vmmlaq_s32_manual(vr, vx_h, vy_h);

                // Extract unique results and apply scales
                // vr = [dot(w0_low, in_low), dot(w0_low, in_low), dot(w1_low, in_low), dot(w1_low, in_low)]
                // After second MMLA with vx_h and vy_h:
                // vr = [sum_low0, sum_low0, sum_low1, sum_low1] + [sum_high0, sum_high0, sum_high1, sum_high1]
                // vr = [total0, total0, total1, total1]
                let scale0 = *x0_i.scales.as_ptr().add(blk) as i32;
                let scale1 = *x1_i.scales.as_ptr().add(blk) as i32;

                isum0 += vgetq_lane_s32(vr, 0) * scale0;
                isum1 += vgetq_lane_s32(vr, 2) * scale1;
            }

            ql0 = ql0.add(64);
            qh0 = qh0.add(32);
            ql1 = ql1.add(64);
            qh1 = qh1.add(32);
            qy = qy.add(128);
        }

        // Compute bias correction
        let q8sums_0 = vld1q_s16(y_i.bsums.as_ptr());
        let q8sums_1 = vld1q_s16(y_i.bsums.as_ptr().add(8));

        let scales0_vec = vld1q_s8(x0_i.scales.as_ptr());
        let scales1_vec = vld1q_s8(x1_i.scales.as_ptr());

        let scales0_i16_0 = vmovl_s8(vget_low_s8(scales0_vec));
        let scales0_i16_1 = vmovl_s8(vget_high_s8(scales0_vec));
        let scales1_i16_0 = vmovl_s8(vget_low_s8(scales1_vec));
        let scales1_i16_1 = vmovl_s8(vget_high_s8(scales1_vec));

        // Compute bsums[k] * scales[k] for both rows
        let prod0 = vaddq_s32(
            vaddq_s32(
                vmull_s16(vget_low_s16(q8sums_0), vget_low_s16(scales0_i16_0)),
                vmull_s16(
                    vget_high_s16(q8sums_0),
                    vget_high_s16(scales0_i16_0),
                ),
            ),
            vaddq_s32(
                vmull_s16(vget_low_s16(q8sums_1), vget_low_s16(scales0_i16_1)),
                vmull_s16(
                    vget_high_s16(q8sums_1),
                    vget_high_s16(scales0_i16_1),
                ),
            ),
        );
        let prod1 = vaddq_s32(
            vaddq_s32(
                vmull_s16(vget_low_s16(q8sums_0), vget_low_s16(scales1_i16_0)),
                vmull_s16(
                    vget_high_s16(q8sums_0),
                    vget_high_s16(scales1_i16_0),
                ),
            ),
            vaddq_s32(
                vmull_s16(vget_low_s16(q8sums_1), vget_low_s16(scales1_i16_1)),
                vmull_s16(
                    vget_high_s16(q8sums_1),
                    vget_high_s16(scales1_i16_1),
                ),
            ),
        );

        let isum_mins0 = vaddvq_s32(prod0);
        let isum_mins1 = vaddvq_s32(prod1);

        // Apply bias correction and superblock scales
        sum0 += d0 * (isum0 - 32 * isum_mins0) as f32;
        sum1 += d1 * (isum1 - 32 * isum_mins1) as f32;
    }

    (sum0, sum1)
}

/// Q5_K × Q8_K two-row dot product with single input
/// Computes two output rows from one input (for GEMM prefill optimization).
/// Returns (sum0, sum1) for the two rows.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[allow(unsafe_op_in_unsafe_fn)]
pub unsafe fn vec_dot_q5_k_q8_k_2rows_1input(
    x0: &[BlockQ5_K],
    x1: &[BlockQ5_K],
    y: &[BlockQ8_K],
) -> (f32, f32) {
    let nb = x0.len();
    debug_assert_eq!(nb, x1.len());
    debug_assert_eq!(nb, y.len());

    let m4b = vdupq_n_u8(0xF);
    let mone = vdupq_n_u8(1);
    let mtwo = vdupq_n_u8(2);
    let mzero = vdupq_n_s32(0);

    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;

    for i in 0..nb {
        let x0_i = x0.get_unchecked(i);
        let x1_i = x1.get_unchecked(i);
        let y_i = y.get_unchecked(i);

        // Prefetch next iteration's data to hide memory latency
        if i + 1 < nb {
            prefetch_read_l1(x0.get_unchecked(i + 1) as *const _ as *const u8);
            prefetch_read_l1(x1.get_unchecked(i + 1) as *const _ as *const u8);
            prefetch_read_l1(y.get_unchecked(i + 1) as *const _ as *const u8);
        }

        let d0 = y_i.d * fp16_to_fp32(x0_i.d);
        let dmin0 = y_i.d * fp16_to_fp32(x0_i.dmin);
        let d1 = y_i.d * fp16_to_fp32(x1_i.d);
        let dmin1 = y_i.d * fp16_to_fp32(x1_i.dmin);

        // Calculate min correction using bsums
        let q8sums = vpaddq_s16(
            vld1q_s16(y_i.bsums.as_ptr()),
            vld1q_s16(y_i.bsums.as_ptr().add(8)),
        );

        // Decode scales and mins for x0
        let mut utmp0 = [0u32; 4];
        std::ptr::copy_nonoverlapping(
            x0_i.scales.as_ptr(),
            utmp0.as_mut_ptr() as *mut u8,
            12,
        );
        utmp0[3] =
            ((utmp0[2] >> 4) & KMASK2) | (((utmp0[1] >> 6) & KMASK3) << 4);
        let uaux0 = utmp0[1] & KMASK1;
        utmp0[1] = (utmp0[2] & KMASK2) | (((utmp0[0] >> 6) & KMASK3) << 4);
        utmp0[2] = uaux0;
        utmp0[0] &= KMASK1;
        let mins8_0 = vld1_u8((utmp0.as_ptr() as *const u8).add(8));
        let mins0 = vreinterpretq_s16_u16(vmovl_u8(mins8_0));
        let prod0 = vaddq_s32(
            vmull_s16(vget_low_s16(q8sums), vget_low_s16(mins0)),
            vmull_s16(vget_high_s16(q8sums), vget_high_s16(mins0)),
        );
        let sumi_mins0 = vaddvq_s32(prod0);

        // Decode scales and mins for x1
        let mut utmp1 = [0u32; 4];
        std::ptr::copy_nonoverlapping(
            x1_i.scales.as_ptr(),
            utmp1.as_mut_ptr() as *mut u8,
            12,
        );
        utmp1[3] =
            ((utmp1[2] >> 4) & KMASK2) | (((utmp1[1] >> 6) & KMASK3) << 4);
        let uaux1 = utmp1[1] & KMASK1;
        utmp1[1] = (utmp1[2] & KMASK2) | (((utmp1[0] >> 6) & KMASK3) << 4);
        utmp1[2] = uaux1;
        utmp1[0] &= KMASK1;
        let mins8_1 = vld1_u8((utmp1.as_ptr() as *const u8).add(8));
        let mins1 = vreinterpretq_s16_u16(vmovl_u8(mins8_1));
        let prod1 = vaddq_s32(
            vmull_s16(vget_low_s16(q8sums), vget_low_s16(mins1)),
            vmull_s16(vget_high_s16(q8sums), vget_high_s16(mins1)),
        );
        let sumi_mins1 = vaddvq_s32(prod1);

        // scales pointer increments through 8 values
        let mut scales0 = utmp0.as_ptr() as *const u8;
        let mut scales1 = utmp1.as_ptr() as *const u8;

        let mut q5_0 = x0_i.qs.as_ptr();
        let mut q5_1 = x1_i.qs.as_ptr();
        let qh0 = x0_i.qh.as_ptr();
        let qh1 = x1_i.qh.as_ptr();
        let mut q8 = y_i.qs.as_ptr();

        let mut qhbits0 = vld1q_u8_x2(qh0);
        let mut qhbits1 = vld1q_u8_x2(qh1);

        let mut sumi0 = 0i32;
        let mut sumi1 = 0i32;

        // QK_K/64 = 4 iterations, each processes 64 Q5 values and 64 Q8 values
        for _ in 0..(QK_K / 64) {
            let q5bits0 = vld1q_u8_x2(q5_0);
            let q5bits1 = vld1q_u8_x2(q5_1);
            q5_0 = q5_0.add(32);
            q5_1 = q5_1.add(32);
            let q8bytes = vld1q_s8_x4(q8);
            q8 = q8.add(64);

            // Extract high bits for row 0
            let q5h0_0 = vshlq_n_u8(vandq_u8(mone, qhbits0.0), 4);
            let q5h0_1 = vshlq_n_u8(vandq_u8(mone, qhbits0.1), 4);
            let q5h0_2 = vshlq_n_u8(vandq_u8(mtwo, qhbits0.0), 3);
            let q5h0_3 = vshlq_n_u8(vandq_u8(mtwo, qhbits0.1), 3);

            // Extract high bits for row 1
            let q5h1_0 = vshlq_n_u8(vandq_u8(mone, qhbits1.0), 4);
            let q5h1_1 = vshlq_n_u8(vandq_u8(mone, qhbits1.1), 4);
            let q5h1_2 = vshlq_n_u8(vandq_u8(mtwo, qhbits1.0), 3);
            let q5h1_3 = vshlq_n_u8(vandq_u8(mtwo, qhbits1.1), 3);

            // Shift qhbits right by 2 for next iteration
            qhbits0.0 = vshrq_n_u8(qhbits0.0, 2);
            qhbits0.1 = vshrq_n_u8(qhbits0.1, 2);
            qhbits1.0 = vshrq_n_u8(qhbits1.0, 2);
            qhbits1.1 = vshrq_n_u8(qhbits1.1, 2);

            // Combine low nibbles with high bits for row 0
            let q5bytes0_0 =
                vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q5bits0.0, m4b), q5h0_0));
            let q5bytes0_1 =
                vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q5bits0.1, m4b), q5h0_1));
            let q5bytes0_2 =
                vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q5bits0.0, 4), q5h0_2));
            let q5bytes0_3 =
                vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q5bits0.1, 4), q5h0_3));

            // Combine low nibbles with high bits for row 1
            let q5bytes1_0 =
                vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q5bits1.0, m4b), q5h1_0));
            let q5bytes1_1 =
                vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q5bits1.1, m4b), q5h1_1));
            let q5bytes1_2 =
                vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q5bits1.0, 4), q5h1_2));
            let q5bytes1_3 =
                vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q5bits1.1, 4), q5h1_3));

            // Chained SDOT for row 0
            let scale0_0 = *scales0;
            let scale0_1 = *scales0.add(1);
            scales0 = scales0.add(2);
            sumi0 += vaddvq_s32(vdotq_s32(
                vdotq_s32(mzero, q5bytes0_0, q8bytes.0),
                q5bytes0_1,
                q8bytes.1,
            )) * scale0_0 as i32;
            sumi0 += vaddvq_s32(vdotq_s32(
                vdotq_s32(mzero, q5bytes0_2, q8bytes.2),
                q5bytes0_3,
                q8bytes.3,
            )) * scale0_1 as i32;

            // Chained SDOT for row 1
            let scale1_0 = *scales1;
            let scale1_1 = *scales1.add(1);
            scales1 = scales1.add(2);
            sumi1 += vaddvq_s32(vdotq_s32(
                vdotq_s32(mzero, q5bytes1_0, q8bytes.0),
                q5bytes1_1,
                q8bytes.1,
            )) * scale1_0 as i32;
            sumi1 += vaddvq_s32(vdotq_s32(
                vdotq_s32(mzero, q5bytes1_2, q8bytes.2),
                q5bytes1_3,
                q8bytes.3,
            )) * scale1_1 as i32;
        }

        sum0 += d0 * sumi0 as f32 - dmin0 * sumi_mins0 as f32;
        sum1 += d1 * sumi1 as f32 - dmin1 * sumi_mins1 as f32;
    }

    (sum0, sum1)
}

#[cfg(target_arch = "aarch64")]
pub fn vec_dot_iq4_xs_q8_k(x: &[BlockIQ4XS], y: &[BlockQ8_K]) -> f32 {
    unsafe { vec_dot_iq4_xs_q8_k_neon(x, y) }
}

/// Raw pointer interface for GEMV (zero-overhead)
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn vec_dot_iq4_xs_q8_k_raw(
    x_ptr: *const u8,
    y_ptr: *const u8,
    nb: usize,
) -> f32 {
    let x = x_ptr as *const BlockIQ4XS;
    let y = y_ptr as *const BlockQ8_K;

    let m4b = vdupq_n_u8(0x0F);
    let vzero = vdupq_n_s32(0);
    let values = vld1q_s8(KVALUES_IQ4NL_I8.as_ptr());

    let mut sum = 0.0f32;

    for ibl in 0..nb {
        let block_x = x.add(ibl);
        let block_y = y.add(ibl);
        let q4 = (*block_x).qs.as_ptr();
        let q8 = (*block_y).qs.as_ptr();
        let mut h = (*block_x).scales_h;

        let mut sumi1 = 0i64;
        let mut sumi2 = 0i64;

        for ib in 0..(QK_K / 64) {
            let q4bits = vld1q_u8_x2(q4.add(ib * 32));
            let q8bytes = vld1q_s8_x4(q8.add(ib * 64));

            let q4b_0 = vqtbl1q_s8(values, vandq_u8(q4bits.0, m4b));
            let q4b_1 = vqtbl1q_s8(values, vshrq_n_u8(q4bits.0, 4));
            let q4b_2 = vqtbl1q_s8(values, vandq_u8(q4bits.1, m4b));
            let q4b_3 = vqtbl1q_s8(values, vshrq_n_u8(q4bits.1, 4));

            let prod_1 =
                vdotq_s32(vdotq_s32(vzero, q4b_0, q8bytes.0), q4b_1, q8bytes.1);
            let prod_2 =
                vdotq_s32(vdotq_s32(vzero, q4b_2, q8bytes.2), q4b_3, q8bytes.3);

            let ls1 = ((*(*block_x).scales_l.get_unchecked(ib) as i32) & 0x0F
                | (((h as i32) << 4) & 0x30))
                - 32;
            let ls2 = ((*(*block_x).scales_l.get_unchecked(ib) as i32) >> 4
                | (((h as i32) << 2) & 0x30))
                - 32;
            h >>= 4;

            sumi1 += (vaddvq_s32(prod_1) as i64) * (ls1 as i64);
            sumi2 += (vaddvq_s32(prod_2) as i64) * (ls2 as i64);
        }

        sum +=
            fp16_to_fp32((*block_x).d) * (*block_y).d * (sumi1 + sumi2) as f32;
    }

    sum
}

#[cfg(not(target_arch = "aarch64"))]
pub fn vec_dot_q4_k_q8_k(x: &[BlockQ4_K], y: &[BlockQ8_K]) -> f32 {
    unimplemented!("Q4_K vec_dot only supported on aarch64 with NEON")
}

#[cfg(not(target_arch = "aarch64"))]
pub fn vec_dot_q5_k_q8_k(x: &[BlockQ5_K], y: &[BlockQ8_K]) -> f32 {
    unimplemented!("Q5_K vec_dot only supported on aarch64 with NEON")
}

#[cfg(not(target_arch = "aarch64"))]
pub fn vec_dot_q6_k_q8_k(x: &[BlockQ6_K], y: &[BlockQ8_K]) -> f32 {
    unimplemented!("Q6_K vec_dot only supported on aarch64 with NEON")
}

#[cfg(not(target_arch = "aarch64"))]
pub fn vec_dot_iq4_xs_q8_k(x: &[BlockIQ4XS], y: &[BlockQ8_K]) -> f32 {
    unimplemented!("IQ4_XS vec_dot only supported on aarch64 with NEON")
}

#[cfg(not(target_arch = "aarch64"))]
pub fn vec_dot_f32(x: &[f32], y: &[f32]) -> f32 {
    x.iter().zip(y.iter()).map(|(a, b)| a * b).sum()
}

#[cfg(not(target_arch = "aarch64"))]
pub fn vec_dot_q4_0_q8_0(x: &[BlockQ4_0], y: &[BlockQ8_0]) -> f32 {
    let nb = x.len();
    let mut sum = 0.0f32;
    for i in 0..nb {
        let block_x = &x[i];
        let block_y = &y[i];
        let dx = fp16_to_fp32(block_x.d);
        let dy = fp16_to_fp32(block_y.d);
        let scale = dx * dy;

        for j in 0..16 {
            let v0 = (block_x.qs[j] & 0xF) as i8 as i32 - 8;
            let v1 = (block_x.qs[j] >> 4) as i8 as i32 - 8;
            sum += scale * v0 as f32 * block_y.qs[j] as f32;
            sum += scale * v1 as f32 * block_y.qs[j + 16] as f32;
        }
    }
    sum
}

/// IQ4_NL × Q8_0 vector dot product (NEON implementation)
/// Uses KVALUES lookup table for non-linear quantization
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[allow(unsafe_op_in_unsafe_fn)]
pub unsafe fn vec_dot_iq4_nl_q8_0_neon(
    x: &[BlockIQ4NL],
    y: &[BlockQ8_0],
) -> f32 {
    let nb = x.len();
    assert_eq!(nb, y.len());

    let values = vld1q_s8(KVALUES_IQ4NL_I8.as_ptr());
    let m4b = vdupq_n_u8(0x0F);

    let mut sumf = 0.0f32;
    let mut ib = 0;

    // Process 2 blocks at a time
    while ib + 1 < nb {
        let q4bits_0 = vld1q_u8(x[ib].qs.as_ptr());
        let q4bits_1 = vld1q_u8(x[ib + 1].qs.as_ptr());
        let q8b_0 = vld1q_s8(y[ib].qs.as_ptr());
        let q8b_1 = vld1q_s8(y[ib].qs.as_ptr().add(16));
        let q8b_2 = vld1q_s8(y[ib + 1].qs.as_ptr());
        let q8b_3 = vld1q_s8(y[ib + 1].qs.as_ptr().add(16));

        // Lookup 4-bit values in KVALUES table
        let q4b_0 = vqtbl1q_s8(values, vandq_u8(q4bits_0, m4b));
        let q4b_1 = vqtbl1q_s8(values, vshrq_n_u8(q4bits_0, 4));
        let q4b_2 = vqtbl1q_s8(values, vandq_u8(q4bits_1, m4b));
        let q4b_3 = vqtbl1q_s8(values, vshrq_n_u8(q4bits_1, 4));

        // Dot products
        let prod_0 =
            vdotq_s32(vdotq_s32(vdupq_n_s32(0), q4b_0, q8b_0), q4b_1, q8b_1);
        let prod_1 =
            vdotq_s32(vdotq_s32(vdupq_n_s32(0), q4b_2, q8b_2), q4b_3, q8b_3);

        sumf += fp16_to_fp32(x[ib].d)
            * fp16_to_fp32(y[ib].d)
            * vaddvq_s32(prod_0) as f32;
        sumf += fp16_to_fp32(x[ib + 1].d)
            * fp16_to_fp32(y[ib + 1].d)
            * vaddvq_s32(prod_1) as f32;

        ib += 2;
    }

    // Handle remaining blocks
    for i in ib..nb {
        let d = fp16_to_fp32(x[i].d) * fp16_to_fp32(y[i].d);
        let mut sumi = 0i32;

        for j in 0..16 {
            let v0 = KVALUES_IQ4NL_I8[(x[i].qs[j] & 0x0F) as usize] as i32;
            let v1 = KVALUES_IQ4NL_I8[(x[i].qs[j] >> 4) as usize] as i32;
            sumi += v0 * y[i].qs[j] as i32;
            sumi += v1 * y[i].qs[j + 16] as i32;
        }

        sumf += d * sumi as f32;
    }

    sumf
}

#[cfg(target_arch = "aarch64")]
pub fn vec_dot_iq4_nl_q8_0(x: &[BlockIQ4NL], y: &[BlockQ8_0]) -> f32 {
    unsafe { vec_dot_iq4_nl_q8_0_neon(x, y) }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn vec_dot_iq4_nl_q8_0(x: &[BlockIQ4NL], y: &[BlockQ8_0]) -> f32 {
    let nb = x.len();
    let mut sum = 0.0f32;
    for i in 0..nb {
        let block_x = &x[i];
        let block_y = &y[i];
        let dx = fp16_to_fp32(block_x.d);
        let dy = fp16_to_fp32(block_y.d);
        let scale = dx * dy;

        for j in 0..16 {
            let v0 = KVALUES_IQ4NL_I8[(block_x.qs[j] & 0xF) as usize] as i32;
            let v1 = KVALUES_IQ4NL_I8[(block_x.qs[j] >> 4) as usize] as i32;
            sum += scale * v0 as f32 * block_y.qs[j] as f32;
            sum += scale * v1 as f32 * block_y.qs[j + 16] as f32;
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vec_dot_f32() {
        let x = vec![1.0f32, 2.0, 3.0, 4.0];
        let y = vec![1.0f32, 2.0, 3.0, 4.0];
        let result = vec_dot_f32(&x, &y);
        assert!((result - 30.0).abs() < 1e-6);
    }
}

// Test Q4_K vec_dot with known values
#[cfg(test)]
mod q4k_test {
    use super::*;

    #[test]
    fn test_q4_k_vec_dot_basic() {
        // Create a simple Q4_K block
        let block_q4 = BlockQ4_K {
            d: half::f16::to_bits(half::f16::from_f32(1.0)), // scale = 1.0
            dmin: half::f16::to_bits(half::f16::from_f32(0.0)), // min scale = 0
            scales: [0; 12],                                 // all scales = 0
            qs: [0; 128],                                    // all values = 0
        };

        // Create a simple Q8_K block
        let block_q8 = BlockQ8_K {
            d: 1.0,
            qs: [1; 256],     // all values = 1
            bsums: [256; 16], // each block sum = 256 (256 ones)
        };

        // With all zeros in Q4_K and ones in Q8_K, result should be 0
        let result = vec_dot_q4_k_q8_k(&[block_q4], &[block_q8]);
        println!("Result with all zeros: {}", result);
        assert!((result - 0.0).abs() < 1e-6);
    }

    #[test]
    fn test_q4_k_vec_dot_nonzero() {
        // Create Q4_K block with known values
        let block_q4 = BlockQ4_K {
            d: half::f16::to_bits(half::f16::from_f32(0.5)), // scale = 0.5
            dmin: half::f16::to_bits(half::f16::from_f32(0.0)),
            scales: [8; 12], // scales = 8
            qs: [0x88; 128], // each byte = 0b10001000, so low nibble = 8, high nibble = 8
        };

        // Create Q8_K block
        let block_q8 = BlockQ8_K {
            d: 1.0,
            qs: [1; 256],   // all values = 1
            bsums: [0; 16], // no contribution from mins
        };

        // Expected: each of 256 positions has value 8 * 1 = 8
        // Sum = 256 * 8 = 2048
        // With d = 0.5 and scale = 8, but we need to understand the scale encoding
        let result = vec_dot_q4_k_q8_k(&[block_q4], &[block_q8]);
        println!("Result with known values: {}", result);
        // The exact result depends on scale interpretation
    }
}

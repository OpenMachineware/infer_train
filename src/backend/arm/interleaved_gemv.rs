// Interleaved GEMV kernels for decode path (single token inference)
// Uses 8-column interleaved weights for cache efficiency
// High-performance NEON DOTPROD implementation

#[cfg(target_arch = "aarch64")]
use crate::types::fp16_to_fp32;
use crate::types::{
    BlockIQ4NLx4, BlockIQ4NLx8, BlockIQ4XSx8, BlockQ1_0x4, BlockQ1_0x8,
    BlockQ2_Kx8, BlockQ4_0x4, BlockQ4_0x8, BlockQ4_Kx8, BlockQ5_Kx8,
    BlockQ6_Kx8, BlockQ8_0, BlockQ8_0x4, BlockQ8_0x8, BlockQ8_K, QK_K,
};

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

const QK4_0: usize = 32;
const QK1_0: usize = 32;

/// Non-linear quantization lookup table for IQ4 formats
#[cfg(target_arch = "aarch64")]
const KVALUES_IQ4NL_I8: [i8; 16] =
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

// ============================================================================
// IQ4_XS Parallel GEMV (high-performance decode path)
// ============================================================================

/// Work data for parallel IQ4_XS GEMV
#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct GemvIQ4XSWorkData {
    weight: usize,
    input: usize,
    output: usize,
    nb: usize,
    n_col_groups: usize,
}

/// High-performance parallel GEMV for IQ4_XS weights with Q8_K input
/// Uses work stealing for load balancing across threads
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemv_iq4_xs_x8_q8_k_parallel(
    weight: &[BlockIQ4XSx8],
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_threads: usize,
) {
    use crate::backend::thread_pool::parallel_stealing_raw;

    let nb = in_features / QK_K;
    assert!(out_features % 8 == 0, "out_features must be multiple of 8");
    assert!(nb > 0, "in_features must be multiple of QK_K");

    let n_col_groups = out_features / 8;

    let chunk_size = 64 / 8; // 8 column groups per chunk
    let n_chunks = (n_col_groups + chunk_size - 1) / chunk_size;

    let work = GemvIQ4XSWorkData {
        weight: weight.as_ptr() as usize,
        input: input.as_ptr() as usize,
        output: output.as_mut_ptr() as usize,
        nb,
        n_col_groups,
    };

    unsafe fn work_fn(chunk_idx: usize, _tid: usize, data: *const u8) {
        let work = &*(data as *const GemvIQ4XSWorkData);
        let weight = std::slice::from_raw_parts(
            work.weight as *const BlockIQ4XSx8,
            work.n_col_groups * work.nb,
        );
        let input =
            std::slice::from_raw_parts(work.input as *const BlockQ8_K, work.nb);
        let output = std::slice::from_raw_parts_mut(
            work.output as *mut f32,
            work.n_col_groups * 8,
        );

        let m4b = vdupq_n_u8(0x0f);
        let vzero = vdupq_n_s32(0);
        let values = vld1q_s8(KVALUES_IQ4NL_I8.as_ptr());

        let chunk_size = 64 / 8;
        let col_group_start = chunk_idx * chunk_size;
        let col_group_end =
            (col_group_start + chunk_size).min(work.n_col_groups);

        for x in col_group_start..col_group_end {
            let q4_ptr = weight.as_ptr().add(x * work.nb);
            let out_col_start = x * 8;

            let mut acc_f32_0 = vdupq_n_f32(0.0f32);
            let mut acc_f32_1 = vdupq_n_f32(0.0f32);

            for b in 0..work.nb {
                let q4 = &*q4_ptr.add(b);
                let q8 = &input[b];

                let d_arr_0: [f32; 4] = [
                    fp16_to_fp32(q4.d[0]),
                    fp16_to_fp32(q4.d[1]),
                    fp16_to_fp32(q4.d[2]),
                    fp16_to_fp32(q4.d[3]),
                ];
                let d_arr_1: [f32; 4] = [
                    fp16_to_fp32(q4.d[4]),
                    fp16_to_fp32(q4.d[5]),
                    fp16_to_fp32(q4.d[6]),
                    fp16_to_fp32(q4.d[7]),
                ];
                let q4_d_0 = vld1q_f32(d_arr_0.as_ptr());
                let q4_d_1 = vld1q_f32(d_arr_1.as_ptr());
                let q8_d = vdupq_n_f32(q8.d);
                let sb_scale_0 = vmulq_f32(q4_d_0, q8_d);
                let sb_scale_1 = vmulq_f32(q4_d_1, q8_d);

                for ib in 0..4 {
                    let mut ls: [i32; 8] = [0; 8];
                    for col in 0..8 {
                        let scales_l = q4.scales_l[col * 4 + ib];
                        let scales_h = q4.scales_h[col];
                        ls[col] = ((scales_l & 0x0F) as i32
                            | (((scales_h as i32) << (4 * ib)) & 0x30))
                            - 32;
                    }

                    let ls_vec_0 = vld1q_s32(ls.as_ptr());
                    let ls_vec_1 = vld1q_s32(ls.as_ptr().add(4));

                    let q4_offset = ib * 32;
                    let q8_offset = ib * 64;

                    let mut acc_s32_0 = vdupq_n_s32(0);
                    let mut acc_s32_1 = vdupq_n_s32(0);

                    for k in 0..8 {
                        let q8_chunk =
                            vld1q_s8(q8.qs.as_ptr().add(q8_offset + k * 16));

                        let q4bits_0 =
                            vld1q_u8(q4.qs.as_ptr().add(q4_offset + k * 4));
                        let q4bits_1 = vld1q_u8(
                            q4.qs.as_ptr().add(128 + q4_offset + k * 4),
                        );

                        let q4b_lo_0 =
                            vqtbl1q_s8(values, vandq_u8(q4bits_0, m4b));
                        let q4b_hi_0 =
                            vqtbl1q_s8(values, vshrq_n_u8(q4bits_0, 4));
                        let q4b_lo_1 =
                            vqtbl1q_s8(values, vandq_u8(q4bits_1, m4b));
                        let q4b_hi_1 =
                            vqtbl1q_s8(values, vshrq_n_u8(q4bits_1, 4));

                        acc_s32_0 = vdotq_s32(acc_s32_0, q4b_lo_0, q8_chunk);
                        acc_s32_0 = vdotq_s32(acc_s32_0, q4b_hi_0, q8_chunk);
                        acc_s32_1 = vdotq_s32(acc_s32_1, q4b_lo_1, q8_chunk);
                        acc_s32_1 = vdotq_s32(acc_s32_1, q4b_hi_1, q8_chunk);
                    }

                    acc_f32_0 = vmlaq_f32(
                        acc_f32_0,
                        vcvtq_f32_s32(vmulq_s32(acc_s32_0, ls_vec_0)),
                        sb_scale_0,
                    );
                    acc_f32_1 = vmlaq_f32(
                        acc_f32_1,
                        vcvtq_f32_s32(vmulq_s32(acc_s32_1, ls_vec_1)),
                        sb_scale_1,
                    );
                }
            }

            vst1q_f32(output.as_mut_ptr().add(out_col_start), acc_f32_0);
            vst1q_f32(output.as_mut_ptr().add(out_col_start + 4), acc_f32_1);
        }
    }

    parallel_stealing_raw(
        n_chunks,
        n_threads,
        work_fn,
        &work as *const _ as *const u8,
    );
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemv_iq4_xs_x8_q8_k_parallel(
    _weight: &[BlockIQ4XSx8],
    _input: &[BlockQ8_K],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
    _n_threads: usize,
) {
    unimplemented!("Parallel GEMV requires aarch64 with DOTPROD");
}

// ============================================================================
// IQ4_NL Parallel GEMV (high-performance decode path)
// ============================================================================

/// Work data for parallel IQ4_NL GEMV
#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct GemvIQ4NLWorkData {
    weight: usize,
    input: usize,
    output: usize,
    nb: usize,
    n_col_groups: usize,
}

/// High-performance parallel GEMV for IQ4_NL weights with Q8_0 input
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemv_iq4_nl_x8_q8_0_parallel(
    weight: &[BlockIQ4NLx8],
    input: &[BlockQ8_0],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_threads: usize,
) {
    use crate::backend::thread_pool::parallel_stealing_raw;

    let nb = in_features / QK4_0;
    assert!(out_features % 8 == 0, "out_features must be multiple of 8");
    assert!(nb > 0, "in_features must be multiple of QK4_0");

    let n_col_groups = out_features / 8;

    let chunk_size = 64 / 8;
    let n_chunks = (n_col_groups + chunk_size - 1) / chunk_size;

    let work = GemvIQ4NLWorkData {
        weight: weight.as_ptr() as usize,
        input: input.as_ptr() as usize,
        output: output.as_mut_ptr() as usize,
        nb,
        n_col_groups,
    };

    unsafe fn work_fn(chunk_idx: usize, _tid: usize, data: *const u8) {
        let work = &*(data as *const GemvIQ4NLWorkData);
        let weight = std::slice::from_raw_parts(
            work.weight as *const BlockIQ4NLx8,
            work.n_col_groups * work.nb,
        );
        let input =
            std::slice::from_raw_parts(work.input as *const BlockQ8_0, work.nb);
        let output = std::slice::from_raw_parts_mut(
            work.output as *mut f32,
            work.n_col_groups * 8,
        );

        let m4b = vdupq_n_u8(0x0f);
        let vzero = vdupq_n_s32(0);
        let values = vld1q_s8(KVALUES_IQ4NL_I8.as_ptr());

        let chunk_size = 64 / 8;
        let col_group_start = chunk_idx * chunk_size;
        let col_group_end =
            (col_group_start + chunk_size).min(work.n_col_groups);

        for x in col_group_start..col_group_end {
            let q4_ptr = weight.as_ptr().add(x * work.nb);
            let out_col_start = x * 8;

            let mut acc_f32_0 = vdupq_n_f32(0.0f32);
            let mut acc_f32_1 = vdupq_n_f32(0.0f32);

            for b in 0..work.nb {
                let q4 = &*q4_ptr.add(b);
                let q8 = &input[b];

                let d_arr_0: [f32; 4] = [
                    fp16_to_fp32(q4.d[0]),
                    fp16_to_fp32(q4.d[1]),
                    fp16_to_fp32(q4.d[2]),
                    fp16_to_fp32(q4.d[3]),
                ];
                let d_arr_1: [f32; 4] = [
                    fp16_to_fp32(q4.d[4]),
                    fp16_to_fp32(q4.d[5]),
                    fp16_to_fp32(q4.d[6]),
                    fp16_to_fp32(q4.d[7]),
                ];
                let q4_d_0 = vld1q_f32(d_arr_0.as_ptr());
                let q4_d_1 = vld1q_f32(d_arr_1.as_ptr());
                let q8_d = vdupq_n_f32(fp16_to_fp32(q8.d));
                let sb_scale_0 = vmulq_f32(q4_d_0, q8_d);
                let sb_scale_1 = vmulq_f32(q4_d_1, q8_d);

                // Load q8 data (32 int8 values, split into 2 vectors)
                let q8_0 = vld1q_s8(q8.qs.as_ptr());
                let q8_1 = vld1q_s8(q8.qs.as_ptr().add(16));

                // Process columns 0-3
                let q4bits_0 = vld1q_u8(q4.qs.as_ptr());
                let q4b_lo_0 = vqtbl1q_s8(values, vandq_u8(q4bits_0, m4b));
                let q4b_hi_0 = vqtbl1q_s8(values, vshrq_n_u8(q4bits_0, 4));

                let acc_s32_0 =
                    vdotq_s32(vdotq_s32(vzero, q4b_lo_0, q8_0), q4b_hi_0, q8_1);
                acc_f32_0 =
                    vmlaq_f32(acc_f32_0, vcvtq_f32_s32(acc_s32_0), sb_scale_0);

                // Process columns 4-7
                let q4bits_1 = vld1q_u8(q4.qs.as_ptr().add(16));
                let q4b_lo_1 = vqtbl1q_s8(values, vandq_u8(q4bits_1, m4b));
                let q4b_hi_1 = vqtbl1q_s8(values, vshrq_n_u8(q4bits_1, 4));

                let acc_s32_1 =
                    vdotq_s32(vdotq_s32(vzero, q4b_lo_1, q8_0), q4b_hi_1, q8_1);
                acc_f32_1 =
                    vmlaq_f32(acc_f32_1, vcvtq_f32_s32(acc_s32_1), sb_scale_1);
            }

            vst1q_f32(output.as_mut_ptr().add(out_col_start), acc_f32_0);
            vst1q_f32(output.as_mut_ptr().add(out_col_start + 4), acc_f32_1);
        }
    }

    parallel_stealing_raw(
        n_chunks,
        n_threads,
        work_fn,
        &work as *const _ as *const u8,
    );
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemv_iq4_nl_x8_q8_0_parallel(
    _weight: &[BlockIQ4NLx8],
    _input: &[BlockQ8_0],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
    _n_threads: usize,
) {
    unimplemented!("Parallel GEMV requires aarch64 with DOTPROD");
}

// ============================================================================
// Q4_0 Interleaved GEMV (decode path)
// ============================================================================

/// Interleaved GEMV for Q4_0x4 weights with Q8_0 input
/// Computes 4 output columns at once for single token inference
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemv_q4_0_4x8_q8_0(
    weight: &[BlockQ4_0x4],
    input: &[BlockQ8_0],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
) {
    const QK: usize = 32;
    const NCOLS_INTERLEAVED: usize = 4;
    const BLOCKLEN: usize = 8;

    let nb = in_features / QK;
    assert!(
        out_features % NCOLS_INTERLEAVED == 0,
        "out_features must be multiple of 4"
    );
    assert!(nb > 0, "in_features must be multiple of 32");

    let n_col_groups = out_features / NCOLS_INTERLEAVED;

    for x in 0..n_col_groups {
        let q4_ptr = weight.as_ptr().add(x * nb);
        let mut sumf = [0.0f32; NCOLS_INTERLEAVED];

        for l in 0..nb {
            let q4 = &*q4_ptr.add(l);
            let q8 = &input[l];

            let q8_d = fp16_to_fp32(q8.d);

            // Load q8 data (32 int8 values)
            let q8_0 = vld1q_s8(q8.qs.as_ptr());
            let q8_1 = vld1q_s8(q8.qs.as_ptr().add(16));

            // Process k=0 and k=1 (each k covers 16 elements)
            for k in 0..2 {
                let q4_offset = k * NCOLS_INTERLEAVED * BLOCKLEN;
                let q8_offset = k * BLOCKLEN;

                // Load 4 columns of q4 data, each with 8 values
                for j in 0..NCOLS_INTERLEAVED {
                    let d = fp16_to_fp32(q4.d[j]);
                    let scale = d * q8_d;

                    // Load 8 bytes for this column at this k
                    let q4_bytes =
                        vld1_u8(q4.qs.as_ptr().add(q4_offset + j * BLOCKLEN));

                    // Extend to 16 bytes for processing
                    let q4_bytes_16 = vcombine_u8(q4_bytes, vdup_n_u8(0));

                    // Extract low and high nibbles
                    // v0 = (byte << 4) -> signed low nibble
                    // v1 = (byte & 0xF0) -> signed high nibble
                    let v0 = vreinterpretq_s8_u8(vshlq_n_u8(q4_bytes_16, 4));
                    let v1 = vreinterpretq_s8_u8(vandq_u8(
                        q4_bytes_16,
                        vdupq_n_u8(0xF0),
                    ));

                    // Get corresponding q8 values
                    // For k=0: use first half of q8, for k=1: use second half
                    let q8_low = vld1q_s8(q8.qs.as_ptr().add(q8_offset));
                    let q8_high =
                        vld1q_s8(q8.qs.as_ptr().add(q8_offset + QK / 2));

                    // Dot product
                    let sumi_lo = vdotq_s32(vdupq_n_s32(0), v0, q8_low);
                    let sumi_hi = vdotq_s32(vdupq_n_s32(0), v1, q8_high);

                    // Combine and shift right by 4
                    let sumi = vaddq_s32(sumi_lo, sumi_hi);
                    let sumi_total = vaddvq_s32(vshrq_n_s32(sumi, 4));

                    sumf[j] += sumi_total as f32 * scale;
                }
            }
        }

        for j in 0..NCOLS_INTERLEAVED {
            output[x * NCOLS_INTERLEAVED + j] = sumf[j];
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemv_q4_0_4x8_q8_0(
    _weight: &[BlockQ4_0x4],
    _input: &[BlockQ8_0],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
) {
    unimplemented!("Interleaved GEMV requires aarch64 with DOTPROD");
}

/// Interleaved GEMV for Q4_0x8 weights with Q8_0 input
/// Computes 8 output columns at once for single token inference
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemv_q4_0_8x8_q8_0(
    weight: &[BlockQ4_0x8],
    input: &[BlockQ8_0],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
) {
    const QK: usize = 32;
    const NCOLS_INTERLEAVED: usize = 8;
    const BLOCKLEN: usize = 8;

    let nb = in_features / QK;
    assert!(
        out_features % NCOLS_INTERLEAVED == 0,
        "out_features must be multiple of 8"
    );
    assert!(nb > 0, "in_features must be multiple of 32");

    let n_col_groups = out_features / NCOLS_INTERLEAVED;

    let mF0 = vdupq_n_u8(0xF0);

    for x in 0..n_col_groups {
        let q4_ptr = weight.as_ptr().add(x * nb);

        let mut acc_f32_0 = vdupq_n_f32(0.0f32);
        let mut acc_f32_1 = vdupq_n_f32(0.0f32);

        for l in 0..nb {
            let q4 = &*q4_ptr.add(l);
            let q8 = &input[l];

            // Load scales
            let d_arr_0: [f32; 4] = [
                fp16_to_fp32(q4.d[0]),
                fp16_to_fp32(q4.d[1]),
                fp16_to_fp32(q4.d[2]),
                fp16_to_fp32(q4.d[3]),
            ];
            let d_arr_1: [f32; 4] = [
                fp16_to_fp32(q4.d[4]),
                fp16_to_fp32(q4.d[5]),
                fp16_to_fp32(q4.d[6]),
                fp16_to_fp32(q4.d[7]),
            ];
            let q4_d_0 = vld1q_f32(d_arr_0.as_ptr());
            let q4_d_1 = vld1q_f32(d_arr_1.as_ptr());
            let q8_d = vdupq_n_f32(fp16_to_fp32(q8.d));
            let scale_0 = vmulq_f32(q4_d_0, q8_d);
            let scale_1 = vmulq_f32(q4_d_1, q8_d);

            // Process k=0 and k=1 (each k covers 16 elements)
            for k in 0..2 {
                let q4_base = k * NCOLS_INTERLEAVED * BLOCKLEN;
                let q8_base = k * BLOCKLEN;

                let q8_low = vld1q_s8(q8.qs.as_ptr().add(q8_base));
                let q8_high = vld1q_s8(q8.qs.as_ptr().add(q8_base + QK / 2));

                // Process columns 0-3
                {
                    let mut col_sum = [0i32; 4];
                    for j in 0..4 {
                        let q4_16 = vcombine_u8(
                            vld1_u8(q4.qs.as_ptr().add(q4_base + j * BLOCKLEN)),
                            vdup_n_u8(0),
                        );
                        let v0 = vreinterpretq_s8_u8(vshlq_n_u8(q4_16, 4));
                        let v1 = vreinterpretq_s8_u8(vandq_u8(q4_16, mF0));
                        let sumi_0 = vdotq_s32(vdupq_n_s32(0), v0, q8_low);
                        let sumi_1 = vdotq_s32(vdupq_n_s32(0), v1, q8_high);
                        col_sum[j] =
                            (vaddvq_s32(sumi_0) + vaddvq_s32(sumi_1)) >> 4;
                    }
                    acc_f32_0 = vmlaq_f32(
                        acc_f32_0,
                        vcvtq_f32_s32(vld1q_s32(col_sum.as_ptr())),
                        scale_0,
                    );
                }

                // Process columns 4-7
                {
                    let mut col_sum = [0i32; 4];
                    for j in 0..4 {
                        let q4_16 = vcombine_u8(
                            vld1_u8(
                                q4.qs
                                    .as_ptr()
                                    .add(q4_base + (j + 4) * BLOCKLEN),
                            ),
                            vdup_n_u8(0),
                        );
                        let v0 = vreinterpretq_s8_u8(vshlq_n_u8(q4_16, 4));
                        let v1 = vreinterpretq_s8_u8(vandq_u8(q4_16, mF0));
                        let sumi_0 = vdotq_s32(vdupq_n_s32(0), v0, q8_low);
                        let sumi_1 = vdotq_s32(vdupq_n_s32(0), v1, q8_high);
                        col_sum[j] =
                            (vaddvq_s32(sumi_0) + vaddvq_s32(sumi_1)) >> 4;
                    }
                    acc_f32_1 = vmlaq_f32(
                        acc_f32_1,
                        vcvtq_f32_s32(vld1q_s32(col_sum.as_ptr())),
                        scale_1,
                    );
                }
            }
        }

        let base = x * NCOLS_INTERLEAVED;
        vst1q_f32(output.as_mut_ptr().add(base), acc_f32_0);
        vst1q_f32(output.as_mut_ptr().add(base + 4), acc_f32_1);
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemv_q4_0_8x8_q8_0(
    _weight: &[BlockQ4_0x8],
    _input: &[BlockQ8_0],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
) {
    unimplemented!("Interleaved GEMV requires aarch64 with DOTPROD");
}

/// Multi-threaded interleaved GEMV for Q4_0 weights
#[cfg(target_arch = "aarch64")]
pub unsafe fn gemv_q4_0_8x8_q8_0_parallel(
    weight: &[BlockQ4_0x8],
    input: &[BlockQ8_0],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_threads: usize,
) {
    use crate::backend::thread_pool::parallel_stealing_raw;

    const QK: usize = 32;
    const NCOLS_INTERLEAVED: usize = 8;

    let nb = in_features / QK;
    assert!(
        out_features % NCOLS_INTERLEAVED == 0,
        "out_features must be multiple of 8"
    );
    assert!(nb > 0, "in_features must be multiple of 32");

    let n_col_groups = out_features / NCOLS_INTERLEAVED;
    let chunk_size = 64 / NCOLS_INTERLEAVED;
    let n_chunks = (n_col_groups + chunk_size - 1) / chunk_size;

    #[repr(C)]
    struct WorkData {
        weight: usize,
        input: usize,
        output: usize,
        nb: usize,
        n_col_groups: usize,
    }

    let work = WorkData {
        weight: weight.as_ptr() as usize,
        input: input.as_ptr() as usize,
        output: output.as_mut_ptr() as usize,
        nb,
        n_col_groups,
    };

    unsafe fn work_fn(chunk_idx: usize, _tid: usize, data: *const u8) {
        let work = &*(data as *const WorkData);
        let weight = std::slice::from_raw_parts(
            work.weight as *const BlockQ4_0x8,
            work.n_col_groups * work.nb,
        );
        let input =
            std::slice::from_raw_parts(work.input as *const BlockQ8_0, work.nb);
        let output = std::slice::from_raw_parts_mut(
            work.output as *mut f32,
            work.n_col_groups * 8,
        );

        let chunk_size = 64 / 8;
        let col_group_start = chunk_idx * chunk_size;
        let col_group_end =
            (col_group_start + chunk_size).min(work.n_col_groups);

        let mF0 = vdupq_n_u8(0xF0);

        for x in col_group_start..col_group_end {
            let q4_ptr = weight.as_ptr().add(x * work.nb);
            let out_col_start = x * 8;

            let mut acc_f32_0 = vdupq_n_f32(0.0f32);
            let mut acc_f32_1 = vdupq_n_f32(0.0f32);

            for l in 0..work.nb {
                let q4 = &*q4_ptr.add(l);
                let q8 = &input[l];

                // Load scales
                let d_arr_0: [f32; 4] = [
                    fp16_to_fp32(q4.d[0]),
                    fp16_to_fp32(q4.d[1]),
                    fp16_to_fp32(q4.d[2]),
                    fp16_to_fp32(q4.d[3]),
                ];
                let d_arr_1: [f32; 4] = [
                    fp16_to_fp32(q4.d[4]),
                    fp16_to_fp32(q4.d[5]),
                    fp16_to_fp32(q4.d[6]),
                    fp16_to_fp32(q4.d[7]),
                ];
                let q4_d_0 = vld1q_f32(d_arr_0.as_ptr());
                let q4_d_1 = vld1q_f32(d_arr_1.as_ptr());
                let q8_d = vdupq_n_f32(fp16_to_fp32(q8.d));
                let scale_0 = vmulq_f32(q4_d_0, q8_d);
                let scale_1 = vmulq_f32(q4_d_1, q8_d);

                // Process k=0 and k=1
                for k in 0..2 {
                    let q4_base = k * 64;
                    let q8_base = k * 8;

                    let q8_low = vld1q_s8(q8.qs.as_ptr().add(q8_base));
                    let q8_high = vld1q_s8(q8.qs.as_ptr().add(q8_base + 16));

                    // Process columns 0-3
                    {
                        let mut col_sum = [0i32; 4];
                        for j in 0..4 {
                            let q4_16 = vcombine_u8(
                                vld1_u8(q4.qs.as_ptr().add(q4_base + j * 8)),
                                vdup_n_u8(0),
                            );
                            let v0 = vreinterpretq_s8_u8(vshlq_n_u8(q4_16, 4));
                            let v1 = vreinterpretq_s8_u8(vandq_u8(q4_16, mF0));
                            let sumi_0 = vdotq_s32(vdupq_n_s32(0), v0, q8_low);
                            let sumi_1 = vdotq_s32(vdupq_n_s32(0), v1, q8_high);
                            col_sum[j] =
                                (vaddvq_s32(sumi_0) + vaddvq_s32(sumi_1)) >> 4;
                        }
                        acc_f32_0 = vmlaq_f32(
                            acc_f32_0,
                            vcvtq_f32_s32(vld1q_s32(col_sum.as_ptr())),
                            scale_0,
                        );
                    }

                    // Process columns 4-7
                    {
                        let mut col_sum = [0i32; 4];
                        for j in 0..4 {
                            let q4_16 = vcombine_u8(
                                vld1_u8(
                                    q4.qs.as_ptr().add(q4_base + (j + 4) * 8),
                                ),
                                vdup_n_u8(0),
                            );
                            let v0 = vreinterpretq_s8_u8(vshlq_n_u8(q4_16, 4));
                            let v1 = vreinterpretq_s8_u8(vandq_u8(q4_16, mF0));
                            let sumi_0 = vdotq_s32(vdupq_n_s32(0), v0, q8_low);
                            let sumi_1 = vdotq_s32(vdupq_n_s32(0), v1, q8_high);
                            col_sum[j] =
                                (vaddvq_s32(sumi_0) + vaddvq_s32(sumi_1)) >> 4;
                        }
                        acc_f32_1 = vmlaq_f32(
                            acc_f32_1,
                            vcvtq_f32_s32(vld1q_s32(col_sum.as_ptr())),
                            scale_1,
                        );
                    }
                }
            }

            vst1q_f32(output.as_mut_ptr().add(out_col_start), acc_f32_0);
            vst1q_f32(output.as_mut_ptr().add(out_col_start + 4), acc_f32_1);
        }
    }

    parallel_stealing_raw(
        n_chunks,
        n_threads,
        work_fn,
        &work as *const _ as *const u8,
    );
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemv_q4_0_8x8_q8_0_parallel(
    _weight: &[BlockQ4_0x8],
    _input: &[BlockQ8_0],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
    _n_threads: usize,
) {
    unimplemented!("Parallel GEMV requires aarch64 with DOTPROD");
}

// ============================================================================
// Q6_K Interleaved GEMV
// ============================================================================

/// Interleaved GEMV for Q6_K weights with Q8_K input
/// Computes 8 output columns at once, sharing the input vector
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemv_q6_k_x8_q8_k(
    weight: &[BlockQ6_Kx8],
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
) {
    let nb = in_features / QK_K;
    assert!(out_features % 8 == 0, "out_features must be multiple of 8");
    assert!(nb > 0, "in_features must be multiple of QK_K");

    let n_col_groups = out_features / 8;

    let m4b = vdupq_n_u8(0x0f);
    let mask_lo = vdupq_n_u8(0x03);
    let mask_hi = vdupq_n_u8(0x30);

    for x in 0..n_col_groups {
        let q6_ptr = weight.as_ptr().add(x * nb);

        let mut acc_f32_0 = vdupq_n_f32(0.0f32);
        let mut acc_f32_1 = vdupq_n_f32(0.0f32);

        for b in 0..nb {
            let q6 = &*q6_ptr.add(b);
            let q8 = &input[b];

            let d_arr_0: [f32; 4] = [
                fp16_to_fp32(q6.d[0]),
                fp16_to_fp32(q6.d[1]),
                fp16_to_fp32(q6.d[2]),
                fp16_to_fp32(q6.d[3]),
            ];
            let d_arr_1: [f32; 4] = [
                fp16_to_fp32(q6.d[4]),
                fp16_to_fp32(q6.d[5]),
                fp16_to_fp32(q6.d[6]),
                fp16_to_fp32(q6.d[7]),
            ];
            let q6_d_0 = vld1q_f32(d_arr_0.as_ptr());
            let q6_d_1 = vld1q_f32(d_arr_1.as_ptr());
            let q8_d = vdupq_n_f32(q8.d);
            let sb_scale_0 = vmulq_f32(q6_d_0, q8_d);
            let sb_scale_1 = vmulq_f32(q6_d_1, q8_d);

            let mut q6_scales: [i16; 128] = [0; 128];
            for i in 0..16 {
                let scales = vmovl_s8(vld1_s8(q6.scales.as_ptr().add(i * 8)));
                vst1q_s16(q6_scales.as_mut_ptr().add(i * 8), scales);
            }

            let mut bias_lo = vdupq_n_s32(0);
            let mut bias_hi = vdupq_n_s32(0);

            for i in (0..16).step_by(4) {
                let bsums_vec = vld1_s16(q8.bsums.as_ptr().add(i));
                let scales_lo_0 = vld1_s16(q6_scales.as_ptr().add((i + 0) * 8));
                let scales_hi_0 =
                    vld1_s16(q6_scales.as_ptr().add((i + 0) * 8 + 4));
                let scales_lo_1 = vld1_s16(q6_scales.as_ptr().add((i + 1) * 8));
                let scales_hi_1 =
                    vld1_s16(q6_scales.as_ptr().add((i + 1) * 8 + 4));
                let scales_lo_2 = vld1_s16(q6_scales.as_ptr().add((i + 2) * 8));
                let scales_hi_2 =
                    vld1_s16(q6_scales.as_ptr().add((i + 2) * 8 + 4));
                let scales_lo_3 = vld1_s16(q6_scales.as_ptr().add((i + 3) * 8));
                let scales_hi_3 =
                    vld1_s16(q6_scales.as_ptr().add((i + 3) * 8 + 4));

                bias_lo = vmlal_lane_s16(bias_lo, scales_lo_0, bsums_vec, 0);
                bias_hi = vmlal_lane_s16(bias_hi, scales_hi_0, bsums_vec, 0);
                bias_lo = vmlal_lane_s16(bias_lo, scales_lo_1, bsums_vec, 1);
                bias_hi = vmlal_lane_s16(bias_hi, scales_hi_1, bsums_vec, 1);
                bias_lo = vmlal_lane_s16(bias_lo, scales_lo_2, bsums_vec, 2);
                bias_hi = vmlal_lane_s16(bias_hi, scales_hi_2, bsums_vec, 2);
                bias_lo = vmlal_lane_s16(bias_lo, scales_lo_3, bsums_vec, 3);
                bias_hi = vmlal_lane_s16(bias_hi, scales_hi_3, bsums_vec, 3);
            }
            bias_lo = vshlq_n_s32(bias_lo, 5);
            bias_hi = vshlq_n_s32(bias_hi, 5);

            let mut acc_0 = vdupq_n_s32(0);
            let mut acc_1 = vdupq_n_s32(0);

            for half in 0..2 {
                let ql_base = q6.ql.as_ptr().add(half * 512);
                let qh_base = q6.qh.as_ptr().add(half * 256);

                for sb in 0..4 {
                    let q8_base_l = q8.qs.as_ptr().add(half * 128 + sb * 16);
                    let q8_base_h = q8_base_l.add(64);

                    let q8_l_0 = vreinterpretq_s8_s32(vld1q_dup_s32(
                        q8_base_l as *const i32,
                    ));
                    let q8_l_1 = vreinterpretq_s8_s32(vld1q_dup_s32(
                        q8_base_l.add(4) as *const i32,
                    ));
                    let q8_l_2 = vreinterpretq_s8_s32(vld1q_dup_s32(
                        q8_base_l.add(8) as *const i32,
                    ));
                    let q8_l_3 = vreinterpretq_s8_s32(vld1q_dup_s32(
                        q8_base_l.add(12) as *const i32,
                    ));
                    let q8_h_0 = vreinterpretq_s8_s32(vld1q_dup_s32(
                        q8_base_h as *const i32,
                    ));
                    let q8_h_1 = vreinterpretq_s8_s32(vld1q_dup_s32(
                        q8_base_h.add(4) as *const i32,
                    ));
                    let q8_h_2 = vreinterpretq_s8_s32(vld1q_dup_s32(
                        q8_base_h.add(8) as *const i32,
                    ));
                    let q8_h_3 = vreinterpretq_s8_s32(vld1q_dup_s32(
                        q8_base_h.add(12) as *const i32,
                    ));

                    let ql_off_base = sb * QK_K / 2;
                    let qh_off_base = ql_off_base & 255;

                    let q6_ql_0 = vld1q_u8(ql_base.add(ql_off_base));
                    let q6_ql_1 = vld1q_u8(ql_base.add(ql_off_base + 16));
                    let q6_ql_2 = vld1q_u8(ql_base.add(ql_off_base + 32));
                    let q6_ql_3 = vld1q_u8(ql_base.add(ql_off_base + 48));
                    let q6_ql_4 = vld1q_u8(ql_base.add(ql_off_base + 64));
                    let q6_ql_5 = vld1q_u8(ql_base.add(ql_off_base + 80));
                    let q6_ql_6 = vld1q_u8(ql_base.add(ql_off_base + 96));
                    let q6_ql_7 = vld1q_u8(ql_base.add(ql_off_base + 112));

                    let mut q6_qh_0 = vld1q_u8(qh_base.add(qh_off_base));
                    let mut q6_qh_1 = vld1q_u8(qh_base.add(qh_off_base + 16));
                    let mut q6_qh_2 = vld1q_u8(qh_base.add(qh_off_base + 32));
                    let mut q6_qh_3 = vld1q_u8(qh_base.add(qh_off_base + 48));
                    let mut q6_qh_4 = vld1q_u8(qh_base.add(qh_off_base + 64));
                    let mut q6_qh_5 = vld1q_u8(qh_base.add(qh_off_base + 80));
                    let mut q6_qh_6 = vld1q_u8(qh_base.add(qh_off_base + 96));
                    let mut q6_qh_7 = vld1q_u8(qh_base.add(qh_off_base + 112));

                    if sb > 1 {
                        q6_qh_0 = vshrq_n_u8(q6_qh_0, 2);
                        q6_qh_1 = vshrq_n_u8(q6_qh_1, 2);
                        q6_qh_2 = vshrq_n_u8(q6_qh_2, 2);
                        q6_qh_3 = vshrq_n_u8(q6_qh_3, 2);
                        q6_qh_4 = vshrq_n_u8(q6_qh_4, 2);
                        q6_qh_5 = vshrq_n_u8(q6_qh_5, 2);
                        q6_qh_6 = vshrq_n_u8(q6_qh_6, 2);
                        q6_qh_7 = vshrq_n_u8(q6_qh_7, 2);
                    }

                    for g in 0..2 {
                        let mut sb_acc_l = vdupq_n_s32(0);
                        let mut sb_acc_h = vdupq_n_s32(0);

                        for chunk in 0..4 {
                            let idx = chunk * 2 + g;

                            let q6_ql = match idx {
                                0 => q6_ql_0,
                                1 => q6_ql_1,
                                2 => q6_ql_2,
                                3 => q6_ql_3,
                                4 => q6_ql_4,
                                5 => q6_ql_5,
                                6 => q6_ql_6,
                                7 => q6_ql_7,
                                _ => q6_ql_0,
                            };
                            let q6_qh = match idx {
                                0 => q6_qh_0,
                                1 => q6_qh_1,
                                2 => q6_qh_2,
                                3 => q6_qh_3,
                                4 => q6_qh_4,
                                5 => q6_qh_5,
                                6 => q6_qh_6,
                                7 => q6_qh_7,
                                _ => q6_qh_0,
                            };

                            let q6_qs_hh = vandq_u8(q6_qh, mask_hi);

                            let q6_l = vreinterpretq_s8_u8(vsliq_n_u8(
                                vandq_u8(q6_ql, m4b),
                                vandq_u8(q6_qh, mask_lo),
                                4,
                            ));
                            let q6_h = vreinterpretq_s8_u8(vorrq_u8(
                                vshrq_n_u8(q6_ql, 4),
                                q6_qs_hh,
                            ));

                            let q8_l = match chunk {
                                0 => q8_l_0,
                                1 => q8_l_1,
                                2 => q8_l_2,
                                3 => q8_l_3,
                                _ => q8_l_0,
                            };
                            let q8_h = match chunk {
                                0 => q8_h_0,
                                1 => q8_h_1,
                                2 => q8_h_2,
                                3 => q8_h_3,
                                _ => q8_h_0,
                            };

                            sb_acc_l = vdotq_s32(sb_acc_l, q6_l, q8_l);
                            sb_acc_h = vdotq_s32(sb_acc_h, q6_h, q8_h);
                        }

                        let scale_idx_l = half * 8 + sb;
                        let scale_idx_h = half * 8 + sb + 4;

                        let scale_vec_l = vmovl_s16(vld1_s16(
                            q6_scales.as_ptr().add(scale_idx_l * 8 + g * 4),
                        ));
                        let scale_vec_h = vmovl_s16(vld1_s16(
                            q6_scales.as_ptr().add(scale_idx_h * 8 + g * 4),
                        ));

                        if g == 0 {
                            acc_0 = vmlaq_s32(acc_0, sb_acc_l, scale_vec_l);
                            acc_0 = vmlaq_s32(acc_0, sb_acc_h, scale_vec_h);
                        } else {
                            acc_1 = vmlaq_s32(acc_1, sb_acc_l, scale_vec_l);
                            acc_1 = vmlaq_s32(acc_1, sb_acc_h, scale_vec_h);
                        }
                    }
                }
            }

            acc_0 = vsubq_s32(acc_0, bias_lo);
            acc_1 = vsubq_s32(acc_1, bias_hi);

            let w_0123 = vmulq_f32(vcvtq_f32_s32(acc_0), sb_scale_0);
            let w_4567 = vmulq_f32(vcvtq_f32_s32(acc_1), sb_scale_1);

            acc_f32_0 = vaddq_f32(acc_f32_0, w_0123);
            acc_f32_1 = vaddq_f32(acc_f32_1, w_4567);
        }

        let base = x * 8;
        vst1q_f32(output.as_mut_ptr().add(base), acc_f32_0);
        vst1q_f32(output.as_mut_ptr().add(base + 4), acc_f32_1);
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemv_q6_k_x8_q8_k(
    _weight: &[BlockQ6_Kx8],
    _input: &[BlockQ8_K],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
) {
    unimplemented!("Interleaved GEMV requires aarch64 with DOTPROD");
}

// ============================================================================
// Q4_K Interleaved GEMV
// ============================================================================

/// Decode BlockQ4_Kx8/BlockQ5_Kx8 scales and mins (follows llama.cpp's decode_q_Kx8_6bit_scales)
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn decode_scales_mins(
    scales_in: *const u8,
    out_mins: &mut int16x8_t,
    out_scales: &mut [i8; 8],
) {
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    let mut sm: [u32; 3] = [0; 3];
    std::ptr::copy_nonoverlapping(scales_in, sm.as_mut_ptr() as *mut u8, 12);

    let mins_0_3 = sm[1] & KMASK1;
    let mins_4_7 = ((sm[2] >> 4) & KMASK2) | (((sm[1] >> 6) & KMASK3) << 4);

    let mins_u32 = vcreate_u32(mins_0_3 as u64 | ((mins_4_7 as u64) << 32));
    *out_mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins_u32)));

    let scales_u32_0 = sm[0] & KMASK1;
    let scales_u32_1 = (sm[2] & KMASK2) | (((sm[0] >> 6) & KMASK3) << 4);
    let scales_u32: [u32; 2] = [scales_u32_0, scales_u32_1];

    std::ptr::copy_nonoverlapping(
        scales_u32.as_ptr() as *const u8,
        out_scales.as_mut_ptr() as *mut u8,
        8,
    );
}

/// Interleaved GEMV for Q4_K weights with Q8_K input
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemv_q4_k_x8_q8_k(
    weight: &[BlockQ4_Kx8],
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
) {
    let nb = in_features / QK_K;
    assert!(out_features % 8 == 0, "out_features must be multiple of 8");
    assert!(nb > 0, "in_features must be multiple of QK_K");

    let n_col_groups = out_features / 8;
    let m4b = vdupq_n_u8(0x0f);

    for x in 0..n_col_groups {
        let q4_ptr = weight.as_ptr().add(x * nb);

        let mut acc_f32_0 = vdupq_n_f32(0.0f32);
        let mut acc_f32_1 = vdupq_n_f32(0.0f32);

        for b in 0..nb {
            let q4 = &*q4_ptr.add(b);
            let q8 = &input[b];

            let d_arr_0: [f32; 4] = [
                fp16_to_fp32(q4.d[0]),
                fp16_to_fp32(q4.d[1]),
                fp16_to_fp32(q4.d[2]),
                fp16_to_fp32(q4.d[3]),
            ];
            let d_arr_1: [f32; 4] = [
                fp16_to_fp32(q4.d[4]),
                fp16_to_fp32(q4.d[5]),
                fp16_to_fp32(q4.d[6]),
                fp16_to_fp32(q4.d[7]),
            ];
            let q4_d_0 = vld1q_f32(d_arr_0.as_ptr());
            let q4_d_1 = vld1q_f32(d_arr_1.as_ptr());
            let q8_d = vdupq_n_f32(q8.d);
            let sb_scale_0 = vmulq_f32(q4_d_0, q8_d);
            let sb_scale_1 = vmulq_f32(q4_d_1, q8_d);

            let dmin_arr_0: [f32; 4] = [
                fp16_to_fp32(q4.dmin[0]),
                fp16_to_fp32(q4.dmin[1]),
                fp16_to_fp32(q4.dmin[2]),
                fp16_to_fp32(q4.dmin[3]),
            ];
            let dmin_arr_1: [f32; 4] = [
                fp16_to_fp32(q4.dmin[4]),
                fp16_to_fp32(q4.dmin[5]),
                fp16_to_fp32(q4.dmin[6]),
                fp16_to_fp32(q4.dmin[7]),
            ];
            let q4_dmin_0 = vld1q_f32(dmin_arr_0.as_ptr());
            let q4_dmin_1 = vld1q_f32(dmin_arr_1.as_ptr());
            let sb_min_0 = vmulq_f32(q4_dmin_0, q8_d);
            let sb_min_1 = vmulq_f32(q4_dmin_1, q8_d);

            let mut acc_0 = vdupq_n_s32(0);
            let mut acc_1 = vdupq_n_s32(0);
            let mut bias_acc_0 = vdupq_n_s32(0);
            let mut bias_acc_1 = vdupq_n_s32(0);

            for sb in 0..4 {
                let mut q4sb_mins_0 = vdupq_n_s16(0);
                let mut q4sb_mins_1 = vdupq_n_s16(0);
                let mut aux_q4sb_0: [i8; 8] = [0; 8];
                let mut aux_q4sb_1: [i8; 8] = [0; 8];

                decode_scales_mins(
                    q4.scales.as_ptr().add(sb * 24),
                    &mut q4sb_mins_0,
                    &mut aux_q4sb_0,
                );
                decode_scales_mins(
                    q4.scales.as_ptr().add(sb * 24 + 12),
                    &mut q4sb_mins_1,
                    &mut aux_q4sb_1,
                );

                let q4sb_scales_0 = vmovl_s8(vld1_s8(aux_q4sb_0.as_ptr()));
                let q4sb_scales_1 = vmovl_s8(vld1_s8(aux_q4sb_1.as_ptr()));

                let q8_qs_0 = vld1q_s8(q8.qs.as_ptr().add(sb * 64));
                let q8_qs_1 = vld1q_s8(q8.qs.as_ptr().add(sb * 64 + 16));
                let q8_qs_2 = vld1q_s8(q8.qs.as_ptr().add(sb * 64 + 32));
                let q8_qs_3 = vld1q_s8(q8.qs.as_ptr().add(sb * 64 + 48));

                let q4_cols_0 = vld1q_u8(q4.qs.as_ptr().add(sb * QK_K));
                let q4_cols_1 = vld1q_u8(q4.qs.as_ptr().add(sb * QK_K + 16));
                let q4_cols_2 = vld1q_u8(q4.qs.as_ptr().add(sb * QK_K + 32));
                let q4_cols_3 = vld1q_u8(q4.qs.as_ptr().add(sb * QK_K + 48));
                let q4_cols_4 = vld1q_u8(q4.qs.as_ptr().add(sb * QK_K + 64));
                let q4_cols_5 = vld1q_u8(q4.qs.as_ptr().add(sb * QK_K + 80));
                let q4_cols_6 = vld1q_u8(q4.qs.as_ptr().add(sb * QK_K + 96));
                let q4_cols_7 = vld1q_u8(q4.qs.as_ptr().add(sb * QK_K + 112));

                for g in 0..2 {
                    let mut acc_lo = vdupq_n_s32(0);
                    let mut acc_hi = vdupq_n_s32(0);

                    let q8_0 = if g == 0 { q8_qs_0 } else { q8_qs_2 };
                    let q8_1 = if g == 0 { q8_qs_1 } else { q8_qs_3 };
                    let cols_start = g * 4;

                    let col_0 = vandq_u8(
                        if cols_start == 0 { q4_cols_0 } else { q4_cols_4 },
                        m4b,
                    );
                    let col_1 = vandq_u8(
                        if cols_start == 0 { q4_cols_1 } else { q4_cols_5 },
                        m4b,
                    );
                    let col_2 = vandq_u8(
                        if cols_start == 0 { q4_cols_2 } else { q4_cols_6 },
                        m4b,
                    );
                    let col_3 = vandq_u8(
                        if cols_start == 0 { q4_cols_3 } else { q4_cols_7 },
                        m4b,
                    );

                    acc_lo = vdotq_laneq_s32(
                        acc_lo,
                        vreinterpretq_s8_u8(col_0),
                        q8_0,
                        0,
                    );
                    acc_lo = vdotq_laneq_s32(
                        acc_lo,
                        vreinterpretq_s8_u8(col_1),
                        q8_0,
                        1,
                    );
                    acc_lo = vdotq_laneq_s32(
                        acc_lo,
                        vreinterpretq_s8_u8(col_2),
                        q8_0,
                        2,
                    );
                    acc_lo = vdotq_laneq_s32(
                        acc_lo,
                        vreinterpretq_s8_u8(col_3),
                        q8_0,
                        3,
                    );
                    acc_lo = vdotq_laneq_s32(
                        acc_lo,
                        vreinterpretq_s8_u8(col_0),
                        q8_1,
                        0,
                    );
                    acc_lo = vdotq_laneq_s32(
                        acc_lo,
                        vreinterpretq_s8_u8(col_1),
                        q8_1,
                        1,
                    );
                    acc_lo = vdotq_laneq_s32(
                        acc_lo,
                        vreinterpretq_s8_u8(col_2),
                        q8_1,
                        2,
                    );
                    acc_lo = vdotq_laneq_s32(
                        acc_lo,
                        vreinterpretq_s8_u8(col_3),
                        q8_1,
                        3,
                    );

                    let col_0_h = vshrq_n_u8(
                        if cols_start == 0 { q4_cols_0 } else { q4_cols_4 },
                        4,
                    );
                    let col_1_h = vshrq_n_u8(
                        if cols_start == 0 { q4_cols_1 } else { q4_cols_5 },
                        4,
                    );
                    let col_2_h = vshrq_n_u8(
                        if cols_start == 0 { q4_cols_2 } else { q4_cols_6 },
                        4,
                    );
                    let col_3_h = vshrq_n_u8(
                        if cols_start == 0 { q4_cols_3 } else { q4_cols_7 },
                        4,
                    );

                    acc_hi = vdotq_laneq_s32(
                        acc_hi,
                        vreinterpretq_s8_u8(col_0_h),
                        q8_0,
                        0,
                    );
                    acc_hi = vdotq_laneq_s32(
                        acc_hi,
                        vreinterpretq_s8_u8(col_1_h),
                        q8_0,
                        1,
                    );
                    acc_hi = vdotq_laneq_s32(
                        acc_hi,
                        vreinterpretq_s8_u8(col_2_h),
                        q8_0,
                        2,
                    );
                    acc_hi = vdotq_laneq_s32(
                        acc_hi,
                        vreinterpretq_s8_u8(col_3_h),
                        q8_0,
                        3,
                    );
                    acc_hi = vdotq_laneq_s32(
                        acc_hi,
                        vreinterpretq_s8_u8(col_0_h),
                        q8_1,
                        0,
                    );
                    acc_hi = vdotq_laneq_s32(
                        acc_hi,
                        vreinterpretq_s8_u8(col_1_h),
                        q8_1,
                        1,
                    );
                    acc_hi = vdotq_laneq_s32(
                        acc_hi,
                        vreinterpretq_s8_u8(col_2_h),
                        q8_1,
                        2,
                    );
                    acc_hi = vdotq_laneq_s32(
                        acc_hi,
                        vreinterpretq_s8_u8(col_3_h),
                        q8_1,
                        3,
                    );

                    let scales =
                        if g == 0 { q4sb_scales_0 } else { q4sb_scales_1 };
                    let scale_vec = vmovl_s16(vget_low_s16(scales));

                    if g == 0 {
                        acc_0 = vmlaq_s32(acc_0, acc_lo, scale_vec);
                        acc_0 = vmlaq_s32(acc_0, acc_hi, scale_vec);
                    } else {
                        acc_1 = vmlaq_s32(acc_1, acc_lo, scale_vec);
                        acc_1 = vmlaq_s32(acc_1, acc_hi, scale_vec);
                    }
                }

                let bsums = vpaddq_s16(
                    vld1q_s16(q8.bsums.as_ptr().add(sb * 4)),
                    vld1q_s16(q8.bsums.as_ptr().add(sb * 4 + 8)),
                );
                let mut bsums_arr: [i16; 8] = [0; 8];
                vst1q_s16(bsums_arr.as_mut_ptr(), bsums);

                let mins = if sb < 2 { q4sb_mins_0 } else { q4sb_mins_1 };
                let mins_lo = vget_low_s16(mins);

                bias_acc_0 = vmlal_lane_s16(
                    bias_acc_0,
                    mins_lo,
                    vld1_s16(bsums_arr.as_ptr()),
                    0,
                );
                bias_acc_0 = vmlal_lane_s16(
                    bias_acc_0,
                    mins_lo,
                    vld1_s16(bsums_arr.as_ptr().add(1)),
                    1,
                );
                bias_acc_0 = vmlal_lane_s16(
                    bias_acc_0,
                    mins_lo,
                    vld1_s16(bsums_arr.as_ptr().add(2)),
                    2,
                );
                bias_acc_0 = vmlal_lane_s16(
                    bias_acc_0,
                    mins_lo,
                    vld1_s16(bsums_arr.as_ptr().add(3)),
                    3,
                );

                let mins_hi = vget_high_s16(mins);
                bias_acc_1 = vmlal_lane_s16(
                    bias_acc_1,
                    mins_hi,
                    vld1_s16(bsums_arr.as_ptr().add(4)),
                    0,
                );
                bias_acc_1 = vmlal_lane_s16(
                    bias_acc_1,
                    mins_hi,
                    vld1_s16(bsums_arr.as_ptr().add(5)),
                    1,
                );
                bias_acc_1 = vmlal_lane_s16(
                    bias_acc_1,
                    mins_hi,
                    vld1_s16(bsums_arr.as_ptr().add(6)),
                    2,
                );
                bias_acc_1 = vmlal_lane_s16(
                    bias_acc_1,
                    mins_hi,
                    vld1_s16(bsums_arr.as_ptr().add(7)),
                    3,
                );
            }

            acc_0 = vsubq_s32(acc_0, bias_acc_0);
            acc_1 = vsubq_s32(acc_1, bias_acc_1);

            let w_0123 = vmulq_f32(vcvtq_f32_s32(acc_0), sb_scale_0);
            let w_4567 = vmulq_f32(vcvtq_f32_s32(acc_1), sb_scale_1);
            let w_min_0 = vmulq_f32(vcvtq_f32_s32(bias_acc_0), sb_min_0);
            let w_min_1 = vmulq_f32(vcvtq_f32_s32(bias_acc_1), sb_min_1);

            acc_f32_0 = vaddq_f32(acc_f32_0, vsubq_f32(w_0123, w_min_0));
            acc_f32_1 = vaddq_f32(acc_f32_1, vsubq_f32(w_4567, w_min_1));
        }

        let base = x * 8;
        vst1q_f32(output.as_mut_ptr().add(base), acc_f32_0);
        vst1q_f32(output.as_mut_ptr().add(base + 4), acc_f32_1);
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemv_q4_k_x8_q8_k(
    _weight: &[BlockQ4_Kx8],
    _input: &[BlockQ8_K],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
) {
    unimplemented!("Interleaved GEMV requires aarch64 with DOTPROD");
}

// ============================================================================
// Q5_K Interleaved GEMV
// ============================================================================

/// Interleaved GEMV for Q5_K weights with Q8_K input
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemv_q5_k_x8_q8_k(
    weight: &[BlockQ5_Kx8],
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
) {
    let nb = in_features / QK_K;
    assert!(out_features % 8 == 0, "out_features must be multiple of 8");
    assert!(nb > 0, "in_features must be multiple of QK_K");

    const COL_GROUPS: usize = 2;
    let n_col_groups = out_features / 8;

    let m4b = vdupq_n_u8(0x0f);
    let mone = vdupq_n_u8(1);
    let mtwo = vdupq_n_u8(2);

    for x in 0..n_col_groups {
        let q5_ptr = weight.as_ptr().add(x * nb);
        let mut acc_f32: [float32x4_t; COL_GROUPS] =
            [vdupq_n_f32(0.0f32); COL_GROUPS];

        for b in 0..nb {
            let q5 = &*q5_ptr.add(b);
            let q8 = &input[b];

            let d_arr_0: [f32; 4] = [
                fp16_to_fp32(q5.d[0]),
                fp16_to_fp32(q5.d[1]),
                fp16_to_fp32(q5.d[2]),
                fp16_to_fp32(q5.d[3]),
            ];
            let d_arr_1: [f32; 4] = [
                fp16_to_fp32(q5.d[4]),
                fp16_to_fp32(q5.d[5]),
                fp16_to_fp32(q5.d[6]),
                fp16_to_fp32(q5.d[7]),
            ];
            let q5_d_0 = vld1q_f32(d_arr_0.as_ptr());
            let q5_d_1 = vld1q_f32(d_arr_1.as_ptr());
            let q8_d = vdupq_n_f32(q8.d);
            let sb_scale_0 = vmulq_f32(q5_d_0, q8_d);
            let sb_scale_1 = vmulq_f32(q5_d_1, q8_d);

            let dmin_arr_0: [f32; 4] = [
                fp16_to_fp32(q5.dmin[0]),
                fp16_to_fp32(q5.dmin[1]),
                fp16_to_fp32(q5.dmin[2]),
                fp16_to_fp32(q5.dmin[3]),
            ];
            let dmin_arr_1: [f32; 4] = [
                fp16_to_fp32(q5.dmin[4]),
                fp16_to_fp32(q5.dmin[5]),
                fp16_to_fp32(q5.dmin[6]),
                fp16_to_fp32(q5.dmin[7]),
            ];
            let q5_dmin_0 = vld1q_f32(dmin_arr_0.as_ptr());
            let q5_dmin_1 = vld1q_f32(dmin_arr_1.as_ptr());
            let sb_min_0 = vmulq_f32(q5_dmin_0, q8_d);
            let sb_min_1 = vmulq_f32(q5_dmin_1, q8_d);

            let mut bias_acc: [int32x4_t; 2] = [vdupq_n_s32(0); 2];

            let bsums = vpaddq_s16(
                vld1q_s16(q8.bsums.as_ptr()),
                vld1q_s16(q8.bsums.as_ptr().add(8)),
            );
            let mut bsums_arr: [i16; 8] = [0; 8];
            vst1q_s16(bsums_arr.as_mut_ptr(), bsums);

            let mut qh: [[uint8x16_t; 8]; COL_GROUPS] =
                [[vdupq_n_u8(0); 8]; COL_GROUPS];
            for c in 0..COL_GROUPS {
                for i in 0..8 {
                    qh[c][i] = vld1q_u8(q5.qh.as_ptr().add(i * 32 + 16 * c));
                }
            }

            for sb in 0..4 {
                let mut q5sb_mins: [int16x8_t; 2] = [vdupq_n_s16(0); 2];
                let mut aux_q5sb: [[i8; 8]; 2] = [[0; 8]; 2];

                for i in 0..2 {
                    let offset = sb * 24 + i * 12;
                    decode_scales_mins(
                        q5.scales.as_ptr().add(offset),
                        &mut q5sb_mins[i],
                        &mut aux_q5sb[i],
                    );
                }

                let q5sb_scales_0 = vmovl_s8(vld1_s8(aux_q5sb[0].as_ptr()));
                let q5sb_scales_1 = vmovl_s8(vld1_s8(aux_q5sb[1].as_ptr()));

                let q8_qs: [int8x16_t; 4] = [
                    vld1q_s8(q8.qs.as_ptr().add(sb * 64)),
                    vld1q_s8(q8.qs.as_ptr().add(sb * 64 + 16)),
                    vld1q_s8(q8.qs.as_ptr().add(sb * 64 + 32)),
                    vld1q_s8(q8.qs.as_ptr().add(sb * 64 + 48)),
                ];

                let mut acc_lo: [int32x4_t; COL_GROUPS] =
                    [vdupq_n_s32(0); COL_GROUPS];
                let mut acc_hi: [int32x4_t; COL_GROUPS] =
                    [vdupq_n_s32(0); COL_GROUPS];

                for c in 0..COL_GROUPS {
                    let mut q5_lo: [int8x16_t; 8] = [vdupq_n_s8(0); 8];
                    let mut q5_hi: [int8x16_t; 8] = [vdupq_n_s8(0); 8];

                    for i in 0..8 {
                        let q5_cols = vld1q_u8(
                            q5.qs.as_ptr().add(sb * QK_K + i * 32 + 16 * c),
                        );
                        let hbit_lo = vandq_u8(qh[c][i], mone);
                        let hbit_hi = vshlq_n_u8(vandq_u8(qh[c][i], mtwo), 3);
                        qh[c][i] = vshrq_n_u8(qh[c][i], 2);

                        q5_lo[i] = vreinterpretq_s8_u8(vsliq_n_u8(
                            vandq_u8(q5_cols, m4b),
                            hbit_lo,
                            4,
                        ));
                        q5_hi[i] = vreinterpretq_s8_u8(vorrq_u8(
                            vshrq_n_u8(q5_cols, 4),
                            hbit_hi,
                        ));
                    }

                    acc_lo[c] =
                        vdotq_laneq_s32(acc_lo[c], q5_lo[0], q8_qs[0], 0);
                    acc_lo[c] =
                        vdotq_laneq_s32(acc_lo[c], q5_lo[1], q8_qs[0], 1);
                    acc_lo[c] =
                        vdotq_laneq_s32(acc_lo[c], q5_lo[2], q8_qs[0], 2);
                    acc_lo[c] =
                        vdotq_laneq_s32(acc_lo[c], q5_lo[3], q8_qs[0], 3);
                    acc_lo[c] =
                        vdotq_laneq_s32(acc_lo[c], q5_lo[4], q8_qs[1], 0);
                    acc_lo[c] =
                        vdotq_laneq_s32(acc_lo[c], q5_lo[5], q8_qs[1], 1);
                    acc_lo[c] =
                        vdotq_laneq_s32(acc_lo[c], q5_lo[6], q8_qs[1], 2);
                    acc_lo[c] =
                        vdotq_laneq_s32(acc_lo[c], q5_lo[7], q8_qs[1], 3);

                    acc_hi[c] =
                        vdotq_laneq_s32(acc_hi[c], q5_hi[0], q8_qs[2], 0);
                    acc_hi[c] =
                        vdotq_laneq_s32(acc_hi[c], q5_hi[1], q8_qs[2], 1);
                    acc_hi[c] =
                        vdotq_laneq_s32(acc_hi[c], q5_hi[2], q8_qs[2], 2);
                    acc_hi[c] =
                        vdotq_laneq_s32(acc_hi[c], q5_hi[3], q8_qs[2], 3);
                    acc_hi[c] =
                        vdotq_laneq_s32(acc_hi[c], q5_hi[4], q8_qs[3], 0);
                    acc_hi[c] =
                        vdotq_laneq_s32(acc_hi[c], q5_hi[5], q8_qs[3], 1);
                    acc_hi[c] =
                        vdotq_laneq_s32(acc_hi[c], q5_hi[6], q8_qs[3], 2);
                    acc_hi[c] =
                        vdotq_laneq_s32(acc_hi[c], q5_hi[7], q8_qs[3], 3);
                }

                let sc_0123_lo = vget_low_s16(q5sb_scales_0);
                let sc_0123_hi = vget_low_s16(q5sb_scales_1);
                let sumf_0123 = vcvtq_f32_s32(vaddq_s32(
                    vmulq_s32(vmovl_s16(sc_0123_lo), acc_lo[0]),
                    vmulq_s32(vmovl_s16(sc_0123_hi), acc_hi[0]),
                ));
                acc_f32[0] = vfmaq_f32(acc_f32[0], sb_scale_0, sumf_0123);

                let sc_4567_lo = vget_high_s16(q5sb_scales_0);
                let sc_4567_hi = vget_high_s16(q5sb_scales_1);
                let sumf_4567 = vcvtq_f32_s32(vaddq_s32(
                    vmulq_s32(vmovl_s16(sc_4567_lo), acc_lo[1]),
                    vmulq_s32(vmovl_s16(sc_4567_hi), acc_hi[1]),
                ));
                acc_f32[1] = vfmaq_f32(acc_f32[1], sb_scale_1, sumf_4567);

                let bsums_vec_lo = vdup_n_s16(bsums_arr[2 * sb]);
                let bsums_vec_hi = vdup_n_s16(bsums_arr[2 * sb + 1]);

                bias_acc[0] = vmlal_s16(
                    bias_acc[0],
                    bsums_vec_lo,
                    vget_low_s16(q5sb_mins[0]),
                );
                bias_acc[0] = vmlal_s16(
                    bias_acc[0],
                    bsums_vec_hi,
                    vget_low_s16(q5sb_mins[1]),
                );
                bias_acc[1] = vmlal_s16(
                    bias_acc[1],
                    bsums_vec_lo,
                    vget_high_s16(q5sb_mins[0]),
                );
                bias_acc[1] = vmlal_s16(
                    bias_acc[1],
                    bsums_vec_hi,
                    vget_high_s16(q5sb_mins[1]),
                );
            }

            acc_f32[0] =
                vmlsq_f32(acc_f32[0], vcvtq_f32_s32(bias_acc[0]), sb_min_0);
            acc_f32[1] =
                vmlsq_f32(acc_f32[1], vcvtq_f32_s32(bias_acc[1]), sb_min_1);
        }

        let base = x * 8;
        vst1q_f32(output.as_mut_ptr().add(base), acc_f32[0]);
        vst1q_f32(output.as_mut_ptr().add(base + 4), acc_f32[1]);
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemv_q5_k_x8_q8_k(
    _weight: &[BlockQ5_Kx8],
    _input: &[BlockQ8_K],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
) {
    unimplemented!("Interleaved GEMV requires aarch64 with DOTPROD");
}

// ============================================================================
// Multi-threaded GEMV functions for decode (single token inference)
// ============================================================================

/// Work data for parallel Q5_K GEMV
#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct GemvQ5KWorkData {
    weight: usize,
    input: usize,
    output: usize,
    nb: usize,
    n_col_groups: usize,
}

/// Work data for parallel Q4_K GEMV
#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct GemvQ4KWorkData {
    weight: usize,
    input: usize,
    output: usize,
    nb: usize,
    n_col_groups: usize,
}

/// Work data for parallel Q6_K GEMV
#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct GemvQ6KWorkData {
    weight: usize,
    input: usize,
    output: usize,
    nb: usize,
    n_col_groups: usize,
}

/// Multi-threaded interleaved GEMV for Q5_K weights
#[cfg(target_arch = "aarch64")]
pub unsafe fn gemv_q5_k_x8_q8_k_parallel(
    weight: &[BlockQ5_Kx8],
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_threads: usize,
) {
    use crate::backend::thread_pool::parallel_stealing_raw;

    let nb = in_features / QK_K;
    assert!(out_features % 8 == 0, "out_features must be multiple of 8");
    assert!(nb > 0, "in_features must be multiple of QK_K");

    let n_col_groups = out_features / 8;
    let chunk_size = 64 / 8;
    let n_chunks = (n_col_groups + chunk_size - 1) / chunk_size;

    let work = GemvQ5KWorkData {
        weight: weight.as_ptr() as usize,
        input: input.as_ptr() as usize,
        output: output.as_mut_ptr() as usize,
        nb,
        n_col_groups,
    };

    unsafe fn work_fn(chunk_idx: usize, _tid: usize, data: *const u8) {
        let work = &*(data as *const GemvQ5KWorkData);
        let weight = std::slice::from_raw_parts(
            work.weight as *const BlockQ5_Kx8,
            work.n_col_groups * work.nb,
        );
        let input =
            std::slice::from_raw_parts(work.input as *const BlockQ8_K, work.nb);
        let output = std::slice::from_raw_parts_mut(
            work.output as *mut f32,
            work.n_col_groups * 8,
        );

        let chunk_size = 64 / 8;
        let col_group_start = chunk_idx * chunk_size;
        let col_group_end =
            (col_group_start + chunk_size).min(work.n_col_groups);

        let m4b = vdupq_n_u8(0x0f);
        let mone = vdupq_n_u8(1);
        let mtwo = vdupq_n_u8(2);

        for x in col_group_start..col_group_end {
            let q5_ptr = weight.as_ptr().add(x * work.nb);
            let out_col_start = x * 8;

            let mut acc_f32 = [vdupq_n_f32(0.0f32); 2];

            for b in 0..work.nb {
                let q5 = &*q5_ptr.add(b);
                let q8 = &input[b];

                let d_arr_0: [f32; 4] = [
                    fp16_to_fp32(q5.d[0]),
                    fp16_to_fp32(q5.d[1]),
                    fp16_to_fp32(q5.d[2]),
                    fp16_to_fp32(q5.d[3]),
                ];
                let d_arr_1: [f32; 4] = [
                    fp16_to_fp32(q5.d[4]),
                    fp16_to_fp32(q5.d[5]),
                    fp16_to_fp32(q5.d[6]),
                    fp16_to_fp32(q5.d[7]),
                ];
                let q5_d_0 = vld1q_f32(d_arr_0.as_ptr());
                let q5_d_1 = vld1q_f32(d_arr_1.as_ptr());
                let q8_d = vdupq_n_f32(q8.d);
                let sb_scale_0 = vmulq_f32(q5_d_0, q8_d);
                let sb_scale_1 = vmulq_f32(q5_d_1, q8_d);

                let dmin_arr_0: [f32; 4] = [
                    fp16_to_fp32(q5.dmin[0]),
                    fp16_to_fp32(q5.dmin[1]),
                    fp16_to_fp32(q5.dmin[2]),
                    fp16_to_fp32(q5.dmin[3]),
                ];
                let dmin_arr_1: [f32; 4] = [
                    fp16_to_fp32(q5.dmin[4]),
                    fp16_to_fp32(q5.dmin[5]),
                    fp16_to_fp32(q5.dmin[6]),
                    fp16_to_fp32(q5.dmin[7]),
                ];
                let q5_dmin_0 = vld1q_f32(dmin_arr_0.as_ptr());
                let q5_dmin_1 = vld1q_f32(dmin_arr_1.as_ptr());
                let sb_min_0 = vmulq_f32(q5_dmin_0, q8_d);
                let sb_min_1 = vmulq_f32(q5_dmin_1, q8_d);

                let mut bias_acc: [int32x4_t; 2] = [vdupq_n_s32(0); 2];

                let bsums = vpaddq_s16(
                    vld1q_s16(q8.bsums.as_ptr()),
                    vld1q_s16(q8.bsums.as_ptr().add(8)),
                );
                let mut bsums_arr: [i16; 8] = [0; 8];
                vst1q_s16(bsums_arr.as_mut_ptr(), bsums);

                let mut qh: [[uint8x16_t; 8]; 2] = [[vdupq_n_u8(0); 8]; 2];
                for c in 0..2 {
                    for i in 0..8 {
                        qh[c][i] =
                            vld1q_u8(q5.qh.as_ptr().add(i * 32 + 16 * c));
                    }
                }

                for sb in 0..4 {
                    let mut q5sb_mins: [int16x8_t; 2] = [vdupq_n_s16(0); 2];
                    let mut aux_q5sb: [[i8; 8]; 2] = [[0; 8]; 2];

                    for i in 0..2 {
                        let offset = sb * 24 + i * 12;
                        decode_scales_mins(
                            q5.scales.as_ptr().add(offset),
                            &mut q5sb_mins[i],
                            &mut aux_q5sb[i],
                        );
                    }

                    let q5sb_scales_0 = vmovl_s8(vld1_s8(aux_q5sb[0].as_ptr()));
                    let q5sb_scales_1 = vmovl_s8(vld1_s8(aux_q5sb[1].as_ptr()));

                    let q8_qs: [int8x16_t; 4] = [
                        vld1q_s8(q8.qs.as_ptr().add(sb * 64)),
                        vld1q_s8(q8.qs.as_ptr().add(sb * 64 + 16)),
                        vld1q_s8(q8.qs.as_ptr().add(sb * 64 + 32)),
                        vld1q_s8(q8.qs.as_ptr().add(sb * 64 + 48)),
                    ];

                    let mut acc_lo: [int32x4_t; 2] = [vdupq_n_s32(0); 2];
                    let mut acc_hi: [int32x4_t; 2] = [vdupq_n_s32(0); 2];

                    for c in 0..2 {
                        let mut q5_lo: [int8x16_t; 8] = [vdupq_n_s8(0); 8];
                        let mut q5_hi: [int8x16_t; 8] = [vdupq_n_s8(0); 8];

                        for i in 0..8 {
                            let q5_cols = vld1q_u8(
                                q5.qs.as_ptr().add(sb * QK_K + i * 32 + 16 * c),
                            );
                            let hbit_lo = vandq_u8(qh[c][i], mone);
                            let hbit_hi =
                                vshlq_n_u8(vandq_u8(qh[c][i], mtwo), 3);
                            qh[c][i] = vshrq_n_u8(qh[c][i], 2);

                            q5_lo[i] = vreinterpretq_s8_u8(vsliq_n_u8(
                                vandq_u8(q5_cols, m4b),
                                hbit_lo,
                                4,
                            ));
                            q5_hi[i] = vreinterpretq_s8_u8(vorrq_u8(
                                vshrq_n_u8(q5_cols, 4),
                                hbit_hi,
                            ));
                        }

                        acc_lo[c] =
                            vdotq_laneq_s32(acc_lo[c], q5_lo[0], q8_qs[0], 0);
                        acc_hi[c] =
                            vdotq_laneq_s32(acc_hi[c], q5_hi[0], q8_qs[0], 0);
                        acc_lo[c] =
                            vdotq_laneq_s32(acc_lo[c], q5_lo[1], q8_qs[0], 1);
                        acc_hi[c] =
                            vdotq_laneq_s32(acc_hi[c], q5_hi[1], q8_qs[0], 1);
                        acc_lo[c] =
                            vdotq_laneq_s32(acc_lo[c], q5_lo[2], q8_qs[0], 2);
                        acc_hi[c] =
                            vdotq_laneq_s32(acc_hi[c], q5_hi[2], q8_qs[0], 2);
                        acc_lo[c] =
                            vdotq_laneq_s32(acc_lo[c], q5_lo[3], q8_qs[0], 3);
                        acc_hi[c] =
                            vdotq_laneq_s32(acc_hi[c], q5_hi[3], q8_qs[0], 3);

                        acc_lo[c] =
                            vdotq_laneq_s32(acc_lo[c], q5_lo[4], q8_qs[1], 0);
                        acc_hi[c] =
                            vdotq_laneq_s32(acc_hi[c], q5_hi[4], q8_qs[1], 0);
                        acc_lo[c] =
                            vdotq_laneq_s32(acc_lo[c], q5_lo[5], q8_qs[1], 1);
                        acc_hi[c] =
                            vdotq_laneq_s32(acc_hi[c], q5_hi[5], q8_qs[1], 1);
                        acc_lo[c] =
                            vdotq_laneq_s32(acc_lo[c], q5_lo[6], q8_qs[1], 2);
                        acc_hi[c] =
                            vdotq_laneq_s32(acc_hi[c], q5_hi[6], q8_qs[1], 2);
                        acc_lo[c] =
                            vdotq_laneq_s32(acc_lo[c], q5_lo[7], q8_qs[1], 3);
                        acc_hi[c] =
                            vdotq_laneq_s32(acc_hi[c], q5_hi[7], q8_qs[1], 3);
                    }

                    let sc_0123_lo = vget_low_s16(q5sb_scales_0);
                    let sc_0123_hi = vget_low_s16(q5sb_scales_1);
                    let sumf_0123 = vcvtq_f32_s32(vaddq_s32(
                        vmulq_s32(vmovl_s16(sc_0123_lo), acc_lo[0]),
                        vmulq_s32(vmovl_s16(sc_0123_hi), acc_hi[0]),
                    ));
                    acc_f32[0] = vfmaq_f32(acc_f32[0], sb_scale_0, sumf_0123);

                    let sc_4567_lo = vget_high_s16(q5sb_scales_0);
                    let sc_4567_hi = vget_high_s16(q5sb_scales_1);
                    let sumf_4567 = vcvtq_f32_s32(vaddq_s32(
                        vmulq_s32(vmovl_s16(sc_4567_lo), acc_lo[1]),
                        vmulq_s32(vmovl_s16(sc_4567_hi), acc_hi[1]),
                    ));
                    acc_f32[1] = vfmaq_f32(acc_f32[1], sb_scale_1, sumf_4567);

                    let bsums_vec_lo = vdup_n_s16(bsums_arr[2 * sb]);
                    let bsums_vec_hi = vdup_n_s16(bsums_arr[2 * sb + 1]);

                    bias_acc[0] = vmlal_s16(
                        bias_acc[0],
                        bsums_vec_lo,
                        vget_low_s16(q5sb_mins[0]),
                    );
                    bias_acc[0] = vmlal_s16(
                        bias_acc[0],
                        bsums_vec_hi,
                        vget_low_s16(q5sb_mins[1]),
                    );
                    bias_acc[1] = vmlal_s16(
                        bias_acc[1],
                        bsums_vec_lo,
                        vget_high_s16(q5sb_mins[0]),
                    );
                    bias_acc[1] = vmlal_s16(
                        bias_acc[1],
                        bsums_vec_hi,
                        vget_high_s16(q5sb_mins[1]),
                    );
                }

                acc_f32[0] =
                    vmlsq_f32(acc_f32[0], vcvtq_f32_s32(bias_acc[0]), sb_min_0);
                acc_f32[1] =
                    vmlsq_f32(acc_f32[1], vcvtq_f32_s32(bias_acc[1]), sb_min_1);
            }

            vst1q_f32(output.as_mut_ptr().add(out_col_start), acc_f32[0]);
            vst1q_f32(output.as_mut_ptr().add(out_col_start + 4), acc_f32[1]);
        }
    }

    parallel_stealing_raw(
        n_chunks,
        n_threads,
        work_fn,
        &work as *const _ as *const u8,
    );
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemv_q5_k_x8_q8_k_parallel(
    _weight: &[BlockQ5_Kx8],
    _input: &[BlockQ8_K],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
    _n_threads: usize,
) {
    unimplemented!("Parallel GEMV requires aarch64 with DOTPROD");
}

/// Multi-threaded interleaved GEMV for Q4_K weights
#[cfg(target_arch = "aarch64")]
pub unsafe fn gemv_q4_k_x8_q8_k_parallel(
    weight: &[BlockQ4_Kx8],
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_threads: usize,
) {
    use crate::backend::thread_pool::parallel_stealing_raw;

    let nb = in_features / QK_K;
    assert!(out_features % 8 == 0, "out_features must be multiple of 8");
    assert!(nb > 0, "in_features must be multiple of QK_K");

    let n_col_groups = out_features / 8;
    let chunk_size = 64 / 8;
    let n_chunks = (n_col_groups + chunk_size - 1) / chunk_size;

    let work = GemvQ4KWorkData {
        weight: weight.as_ptr() as usize,
        input: input.as_ptr() as usize,
        output: output.as_mut_ptr() as usize,
        nb,
        n_col_groups,
    };

    unsafe fn work_fn(chunk_idx: usize, _tid: usize, data: *const u8) {
        let work = &*(data as *const GemvQ4KWorkData);
        let weight = std::slice::from_raw_parts(
            work.weight as *const BlockQ4_Kx8,
            work.n_col_groups * work.nb,
        );
        let input =
            std::slice::from_raw_parts(work.input as *const BlockQ8_K, work.nb);
        let output = std::slice::from_raw_parts_mut(
            work.output as *mut f32,
            work.n_col_groups * 8,
        );

        let chunk_size = 64 / 8;
        let col_group_start = chunk_idx * chunk_size;
        let col_group_end =
            (col_group_start + chunk_size).min(work.n_col_groups);

        let m4b = vdupq_n_u8(0x0f);

        for x in col_group_start..col_group_end {
            let q4_ptr = weight.as_ptr().add(x * work.nb);
            let out_col_start = x * 8;

            let mut acc_f32_0 = vdupq_n_f32(0.0f32);
            let mut acc_f32_1 = vdupq_n_f32(0.0f32);

            for b in 0..work.nb {
                let q4 = &*q4_ptr.add(b);
                let q8 = &input[b];

                let d_arr_0: [f32; 4] = [
                    fp16_to_fp32(q4.d[0]),
                    fp16_to_fp32(q4.d[1]),
                    fp16_to_fp32(q4.d[2]),
                    fp16_to_fp32(q4.d[3]),
                ];
                let d_arr_1: [f32; 4] = [
                    fp16_to_fp32(q4.d[4]),
                    fp16_to_fp32(q4.d[5]),
                    fp16_to_fp32(q4.d[6]),
                    fp16_to_fp32(q4.d[7]),
                ];
                let q4_d_0 = vld1q_f32(d_arr_0.as_ptr());
                let q4_d_1 = vld1q_f32(d_arr_1.as_ptr());
                let q8_d = vdupq_n_f32(q8.d);
                let sb_scale_0 = vmulq_f32(q4_d_0, q8_d);
                let sb_scale_1 = vmulq_f32(q4_d_1, q8_d);

                let dmin_arr_0: [f32; 4] = [
                    fp16_to_fp32(q4.dmin[0]),
                    fp16_to_fp32(q4.dmin[1]),
                    fp16_to_fp32(q4.dmin[2]),
                    fp16_to_fp32(q4.dmin[3]),
                ];
                let dmin_arr_1: [f32; 4] = [
                    fp16_to_fp32(q4.dmin[4]),
                    fp16_to_fp32(q4.dmin[5]),
                    fp16_to_fp32(q4.dmin[6]),
                    fp16_to_fp32(q4.dmin[7]),
                ];
                let q4_dmin_0 = vld1q_f32(dmin_arr_0.as_ptr());
                let q4_dmin_1 = vld1q_f32(dmin_arr_1.as_ptr());
                let sb_min_0 = vmulq_f32(q4_dmin_0, q8_d);
                let sb_min_1 = vmulq_f32(q4_dmin_1, q8_d);

                let mut bias: [i32; 8] = [0; 8];
                let bsums = vld1q_s16(q8.bsums.as_ptr());
                bias[0] = vgetq_lane_s16(bsums, 0) as i32;
                bias[1] = vgetq_lane_s16(bsums, 1) as i32;
                bias[2] = vgetq_lane_s16(bsums, 2) as i32;
                bias[3] = vgetq_lane_s16(bsums, 3) as i32;
                bias[4] = vgetq_lane_s16(bsums, 4) as i32;
                bias[5] = vgetq_lane_s16(bsums, 5) as i32;
                bias[6] = vgetq_lane_s16(bsums, 6) as i32;
                bias[7] = vgetq_lane_s16(bsums, 7) as i32;

                let mut acc_s32_0 = vdupq_n_s32(0);
                let mut acc_s32_1 = vdupq_n_s32(0);

                for sb in 0..4 {
                    let scales: [i8; 8] = std::ptr::read(
                        q4.scales.as_ptr().add(sb * 8) as *const [i8; 8],
                    );
                    let scales_0 = vmovl_s16(vget_low_s16(vmovl_s8(vld1_s8(
                        scales.as_ptr(),
                    ))));
                    let scales_1 = vmovl_s16(vget_high_s16(vmovl_s8(vld1_s8(
                        scales.as_ptr(),
                    ))));

                    let q8_qs: [int8x16_t; 4] = [
                        vld1q_s8(q8.qs.as_ptr().add(sb * 64)),
                        vld1q_s8(q8.qs.as_ptr().add(sb * 64 + 16)),
                        vld1q_s8(q8.qs.as_ptr().add(sb * 64 + 32)),
                        vld1q_s8(q8.qs.as_ptr().add(sb * 64 + 48)),
                    ];

                    let mut acc_lo_0 = vdupq_n_s32(0);
                    let mut acc_hi_0 = vdupq_n_s32(0);
                    let mut acc_lo_1 = vdupq_n_s32(0);
                    let mut acc_hi_1 = vdupq_n_s32(0);

                    {
                        let q4_qs = vld1q_u8(q4.qs.as_ptr().add(sb * 64));
                        let q8_l = vreinterpretq_s8_u8(vandq_u8(
                            vreinterpretq_u8_s8(q8_qs[0]),
                            m4b,
                        ));
                        let q8_h = vreinterpretq_s8_u8(vshrq_n_u8(
                            vreinterpretq_u8_s8(q8_qs[0]),
                            4,
                        ));
                        let q4_lo = vandq_u8(q4_qs, m4b);
                        let q4_hi = vshrq_n_u8(q4_qs, 4);
                        acc_lo_0 = vdotq_laneq_s32(
                            acc_lo_0,
                            vreinterpretq_s8_u8(q4_lo),
                            q8_l,
                            0,
                        );
                        acc_hi_0 = vdotq_laneq_s32(
                            acc_hi_0,
                            vreinterpretq_s8_u8(q4_hi),
                            q8_h,
                            0,
                        );
                        acc_lo_1 = vdotq_laneq_s32(
                            acc_lo_1,
                            vreinterpretq_s8_u8(q4_lo),
                            q8_l,
                            0,
                        );
                        acc_hi_1 = vdotq_laneq_s32(
                            acc_hi_1,
                            vreinterpretq_s8_u8(q4_hi),
                            q8_h,
                            0,
                        );
                    }
                    {
                        let q4_qs = vld1q_u8(q4.qs.as_ptr().add(sb * 64 + 16));
                        let q8_l = vreinterpretq_s8_u8(vandq_u8(
                            vreinterpretq_u8_s8(q8_qs[1]),
                            m4b,
                        ));
                        let q8_h = vreinterpretq_s8_u8(vshrq_n_u8(
                            vreinterpretq_u8_s8(q8_qs[1]),
                            4,
                        ));
                        let q4_lo = vandq_u8(q4_qs, m4b);
                        let q4_hi = vshrq_n_u8(q4_qs, 4);
                        acc_lo_0 = vdotq_laneq_s32(
                            acc_lo_0,
                            vreinterpretq_s8_u8(q4_lo),
                            q8_l,
                            1,
                        );
                        acc_hi_0 = vdotq_laneq_s32(
                            acc_hi_0,
                            vreinterpretq_s8_u8(q4_hi),
                            q8_h,
                            1,
                        );
                        acc_lo_1 = vdotq_laneq_s32(
                            acc_lo_1,
                            vreinterpretq_s8_u8(q4_lo),
                            q8_l,
                            1,
                        );
                        acc_hi_1 = vdotq_laneq_s32(
                            acc_hi_1,
                            vreinterpretq_s8_u8(q4_hi),
                            q8_h,
                            1,
                        );
                    }
                    {
                        let q4_qs = vld1q_u8(q4.qs.as_ptr().add(sb * 64 + 32));
                        let q8_l = vreinterpretq_s8_u8(vandq_u8(
                            vreinterpretq_u8_s8(q8_qs[2]),
                            m4b,
                        ));
                        let q8_h = vreinterpretq_s8_u8(vshrq_n_u8(
                            vreinterpretq_u8_s8(q8_qs[2]),
                            4,
                        ));
                        let q4_lo = vandq_u8(q4_qs, m4b);
                        let q4_hi = vshrq_n_u8(q4_qs, 4);
                        acc_lo_0 = vdotq_laneq_s32(
                            acc_lo_0,
                            vreinterpretq_s8_u8(q4_lo),
                            q8_l,
                            2,
                        );
                        acc_hi_0 = vdotq_laneq_s32(
                            acc_hi_0,
                            vreinterpretq_s8_u8(q4_hi),
                            q8_h,
                            2,
                        );
                        acc_lo_1 = vdotq_laneq_s32(
                            acc_lo_1,
                            vreinterpretq_s8_u8(q4_lo),
                            q8_l,
                            2,
                        );
                        acc_hi_1 = vdotq_laneq_s32(
                            acc_hi_1,
                            vreinterpretq_s8_u8(q4_hi),
                            q8_h,
                            2,
                        );
                    }
                    {
                        let q4_qs = vld1q_u8(q4.qs.as_ptr().add(sb * 64 + 48));
                        let q8_l = vreinterpretq_s8_u8(vandq_u8(
                            vreinterpretq_u8_s8(q8_qs[3]),
                            m4b,
                        ));
                        let q8_h = vreinterpretq_s8_u8(vshrq_n_u8(
                            vreinterpretq_u8_s8(q8_qs[3]),
                            4,
                        ));
                        let q4_lo = vandq_u8(q4_qs, m4b);
                        let q4_hi = vshrq_n_u8(q4_qs, 4);
                        acc_lo_0 = vdotq_laneq_s32(
                            acc_lo_0,
                            vreinterpretq_s8_u8(q4_lo),
                            q8_l,
                            3,
                        );
                        acc_hi_0 = vdotq_laneq_s32(
                            acc_hi_0,
                            vreinterpretq_s8_u8(q4_hi),
                            q8_h,
                            3,
                        );
                        acc_lo_1 = vdotq_laneq_s32(
                            acc_lo_1,
                            vreinterpretq_s8_u8(q4_lo),
                            q8_l,
                            3,
                        );
                        acc_hi_1 = vdotq_laneq_s32(
                            acc_hi_1,
                            vreinterpretq_s8_u8(q4_hi),
                            q8_h,
                            3,
                        );
                    }

                    acc_s32_0 = vmlaq_s32(
                        acc_s32_0,
                        vaddq_s32(acc_lo_0, acc_hi_0),
                        scales_0,
                    );
                    acc_s32_1 = vmlaq_s32(
                        acc_s32_1,
                        vaddq_s32(acc_lo_1, acc_hi_1),
                        scales_1,
                    );
                }

                let bias_corr_0 =
                    vdupq_n_s32(bias[0] + bias[1] + bias[2] + bias[3]);
                let bias_corr_1 =
                    vdupq_n_s32(bias[4] + bias[5] + bias[6] + bias[7]);

                acc_f32_0 = vmlaq_f32(
                    acc_f32_0,
                    vcvtq_f32_s32(vsubq_s32(acc_s32_0, bias_corr_0)),
                    sb_scale_0,
                );
                acc_f32_1 = vmlaq_f32(
                    acc_f32_1,
                    vcvtq_f32_s32(vsubq_s32(acc_s32_1, bias_corr_1)),
                    sb_scale_1,
                );
            }

            vst1q_f32(output.as_mut_ptr().add(out_col_start), acc_f32_0);
            vst1q_f32(output.as_mut_ptr().add(out_col_start + 4), acc_f32_1);
        }
    }

    parallel_stealing_raw(
        n_chunks,
        n_threads,
        work_fn,
        &work as *const _ as *const u8,
    );
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemv_q4_k_x8_q8_k_parallel(
    _weight: &[BlockQ4_Kx8],
    _input: &[BlockQ8_K],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
    _n_threads: usize,
) {
    unimplemented!("Parallel GEMV requires aarch64 with DOTPROD");
}

/// Multi-threaded interleaved GEMV for Q6_K weights
#[cfg(target_arch = "aarch64")]
pub unsafe fn gemv_q6_k_x8_q8_k_parallel(
    weight: &[BlockQ6_Kx8],
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_threads: usize,
) {
    use crate::backend::thread_pool::parallel_stealing_raw;

    let nb = in_features / QK_K;
    assert!(out_features % 8 == 0, "out_features must be multiple of 8");
    assert!(nb > 0, "in_features must be multiple of QK_K");

    let n_col_groups = out_features / 8;
    let chunk_size = 64 / 8;
    let n_chunks = (n_col_groups + chunk_size - 1) / chunk_size;

    let work = GemvQ6KWorkData {
        weight: weight.as_ptr() as usize,
        input: input.as_ptr() as usize,
        output: output.as_mut_ptr() as usize,
        nb,
        n_col_groups,
    };

    unsafe fn work_fn(chunk_idx: usize, _tid: usize, data: *const u8) {
        let work = &*(data as *const GemvQ6KWorkData);
        let weight = std::slice::from_raw_parts(
            work.weight as *const BlockQ6_Kx8,
            work.n_col_groups * work.nb,
        );
        let input =
            std::slice::from_raw_parts(work.input as *const BlockQ8_K, work.nb);
        let output = std::slice::from_raw_parts_mut(
            work.output as *mut f32,
            work.n_col_groups * 8,
        );

        let chunk_size = 64 / 8;
        let col_group_start = chunk_idx * chunk_size;
        let col_group_end =
            (col_group_start + chunk_size).min(work.n_col_groups);

        let m4b = vdupq_n_u8(0x0f);
        let mask_lo = vdupq_n_u8(0x03);
        let mask_hi = vdupq_n_u8(0x30);
        let mtwo = vdupq_n_u8(2);

        for x in col_group_start..col_group_end {
            let q6_ptr = weight.as_ptr().add(x * work.nb);
            let out_col_start = x * 8;

            let mut acc_f32_0 = vdupq_n_f32(0.0f32);
            let mut acc_f32_1 = vdupq_n_f32(0.0f32);

            for b in 0..work.nb {
                let q6 = &*q6_ptr.add(b);
                let q8 = &input[b];

                let d_arr_0: [f32; 4] = [
                    fp16_to_fp32(q6.d[0]),
                    fp16_to_fp32(q6.d[1]),
                    fp16_to_fp32(q6.d[2]),
                    fp16_to_fp32(q6.d[3]),
                ];
                let d_arr_1: [f32; 4] = [
                    fp16_to_fp32(q6.d[4]),
                    fp16_to_fp32(q6.d[5]),
                    fp16_to_fp32(q6.d[6]),
                    fp16_to_fp32(q6.d[7]),
                ];
                let q6_d_0 = vld1q_f32(d_arr_0.as_ptr());
                let q6_d_1 = vld1q_f32(d_arr_1.as_ptr());
                let q8_d = vdupq_n_f32(q8.d);
                let sb_scale_0 = vmulq_f32(q6_d_0, q8_d);
                let sb_scale_1 = vmulq_f32(q6_d_1, q8_d);

                let mut q6_scales: [i16; 128] = [0; 128];
                for i in 0..16 {
                    let scales_i8 = vld1q_s8(q6.scales.as_ptr().add(i * 8));
                    let scales_i16 = vmovl_s8(vget_low_s8(scales_i8));
                    vst1q_s16(q6_scales.as_mut_ptr().add(i * 8), scales_i16);
                }

                let mut acc_s32_0 = vdupq_n_s32(0);
                let mut acc_s32_1 = vdupq_n_s32(0);

                for sb in 0..4 {
                    let q8_qs: [int8x16_t; 4] = [
                        vld1q_s8(q8.qs.as_ptr().add(sb * 64)),
                        vld1q_s8(q8.qs.as_ptr().add(sb * 64 + 16)),
                        vld1q_s8(q8.qs.as_ptr().add(sb * 64 + 32)),
                        vld1q_s8(q8.qs.as_ptr().add(sb * 64 + 48)),
                    ];

                    let q6_ql = vld1q_u8(q6.ql.as_ptr().add(sb * 128));
                    let q6_qh = vld1q_u8(q6.qh.as_ptr().add(sb * 64));

                    let q6_ql_0123 = vandq_u8(q6_ql, mask_lo);
                    let q6_ql_4567 = vshrq_n_u8(q6_ql, 2);
                    let q6_qh_0123 = vandq_u8(q6_qh, mask_lo);
                    let q6_qh_4567 = vshrq_n_u8(q6_qh, 2);

                    let hbit_lo_0123 = vshlq_n_u8(vandq_u8(q6_qh_0123, m4b), 2);
                    let hbit_hi_0123 = vandq_u8(
                        vshlq_n_u8(vandq_u8(q6_qh_0123, mtwo), 3),
                        m4b,
                    );
                    let hbit_lo_4567 = vshlq_n_u8(vandq_u8(q6_qh_4567, m4b), 2);
                    let hbit_hi_4567 = vandq_u8(
                        vshlq_n_u8(vandq_u8(q6_qh_4567, mtwo), 3),
                        m4b,
                    );

                    let q6_0123_lo =
                        vreinterpretq_s8_u8(vorrq_u8(q6_ql_0123, hbit_lo_0123));
                    let q6_0123_hi = vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8(q6_ql_0123, 4),
                        hbit_hi_0123,
                    ));
                    let q6_4567_lo =
                        vreinterpretq_s8_u8(vorrq_u8(q6_ql_4567, hbit_lo_4567));
                    let q6_4567_hi = vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8(q6_ql_4567, 4),
                        hbit_hi_4567,
                    ));

                    let mut acc_lo_0 = vdupq_n_s32(0);
                    let mut acc_hi_0 = vdupq_n_s32(0);
                    let mut acc_lo_1 = vdupq_n_s32(0);
                    let mut acc_hi_1 = vdupq_n_s32(0);

                    {
                        let q8_l = vreinterpretq_s8_u8(vandq_u8(
                            vreinterpretq_u8_s8(q8_qs[0]),
                            m4b,
                        ));
                        let q8_h = vreinterpretq_s8_u8(vshrq_n_u8(
                            vreinterpretq_u8_s8(q8_qs[0]),
                            4,
                        ));
                        acc_lo_0 =
                            vdotq_laneq_s32(acc_lo_0, q6_0123_lo, q8_l, 0);
                        acc_hi_0 =
                            vdotq_laneq_s32(acc_hi_0, q6_0123_hi, q8_h, 0);
                        acc_lo_1 =
                            vdotq_laneq_s32(acc_lo_1, q6_4567_lo, q8_l, 0);
                        acc_hi_1 =
                            vdotq_laneq_s32(acc_hi_1, q6_4567_hi, q8_h, 0);
                    }
                    {
                        let q8_l = vreinterpretq_s8_u8(vandq_u8(
                            vreinterpretq_u8_s8(q8_qs[1]),
                            m4b,
                        ));
                        let q8_h = vreinterpretq_s8_u8(vshrq_n_u8(
                            vreinterpretq_u8_s8(q8_qs[1]),
                            4,
                        ));
                        acc_lo_0 =
                            vdotq_laneq_s32(acc_lo_0, q6_0123_lo, q8_l, 1);
                        acc_hi_0 =
                            vdotq_laneq_s32(acc_hi_0, q6_0123_hi, q8_h, 1);
                        acc_lo_1 =
                            vdotq_laneq_s32(acc_lo_1, q6_4567_lo, q8_l, 1);
                        acc_hi_1 =
                            vdotq_laneq_s32(acc_hi_1, q6_4567_hi, q8_h, 1);
                    }
                    {
                        let q8_l = vreinterpretq_s8_u8(vandq_u8(
                            vreinterpretq_u8_s8(q8_qs[2]),
                            m4b,
                        ));
                        let q8_h = vreinterpretq_s8_u8(vshrq_n_u8(
                            vreinterpretq_u8_s8(q8_qs[2]),
                            4,
                        ));
                        acc_lo_0 =
                            vdotq_laneq_s32(acc_lo_0, q6_0123_lo, q8_l, 2);
                        acc_hi_0 =
                            vdotq_laneq_s32(acc_hi_0, q6_0123_hi, q8_h, 2);
                        acc_lo_1 =
                            vdotq_laneq_s32(acc_lo_1, q6_4567_lo, q8_l, 2);
                        acc_hi_1 =
                            vdotq_laneq_s32(acc_hi_1, q6_4567_hi, q8_h, 2);
                    }
                    {
                        let q8_l = vreinterpretq_s8_u8(vandq_u8(
                            vreinterpretq_u8_s8(q8_qs[3]),
                            m4b,
                        ));
                        let q8_h = vreinterpretq_s8_u8(vshrq_n_u8(
                            vreinterpretq_u8_s8(q8_qs[3]),
                            4,
                        ));
                        acc_lo_0 =
                            vdotq_laneq_s32(acc_lo_0, q6_0123_lo, q8_l, 3);
                        acc_hi_0 =
                            vdotq_laneq_s32(acc_hi_0, q6_0123_hi, q8_h, 3);
                        acc_lo_1 =
                            vdotq_laneq_s32(acc_lo_1, q6_4567_lo, q8_l, 3);
                        acc_hi_1 =
                            vdotq_laneq_s32(acc_hi_1, q6_4567_hi, q8_h, 3);
                    }

                    let scales_l_0 =
                        vmovl_s16(vld1_s16(q6_scales.as_ptr().add(sb * 8)));
                    let scales_h_0 = vmovl_s16(vld1_s16(
                        q6_scales.as_ptr().add((sb + 4) * 8),
                    ));
                    let scales_l_1 =
                        vmovl_s16(vld1_s16(q6_scales.as_ptr().add(sb * 8 + 4)));
                    let scales_h_1 = vmovl_s16(vld1_s16(
                        q6_scales.as_ptr().add((sb + 4) * 8 + 4),
                    ));

                    acc_s32_0 = vmlaq_s32(
                        acc_s32_0,
                        vaddq_s32(acc_lo_0, acc_hi_0),
                        scales_l_0,
                    );
                    acc_s32_1 = vmlaq_s32(
                        acc_s32_1,
                        vaddq_s32(acc_lo_1, acc_hi_1),
                        scales_l_1,
                    );
                }

                acc_f32_0 =
                    vmlaq_f32(acc_f32_0, vcvtq_f32_s32(acc_s32_0), sb_scale_0);
                acc_f32_1 =
                    vmlaq_f32(acc_f32_1, vcvtq_f32_s32(acc_s32_1), sb_scale_1);
            }

            vst1q_f32(output.as_mut_ptr().add(out_col_start), acc_f32_0);
            vst1q_f32(output.as_mut_ptr().add(out_col_start + 4), acc_f32_1);
        }
    }

    parallel_stealing_raw(
        n_chunks,
        n_threads,
        work_fn,
        &work as *const _ as *const u8,
    );
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemv_q6_k_x8_q8_k_parallel(
    _weight: &[BlockQ6_Kx8],
    _input: &[BlockQ8_K],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
    _n_threads: usize,
) {
    unimplemented!("Parallel GEMV requires aarch64 with DOTPROD");
}

// ============================================================================
// Q4_0_4x4 GEMV (blocklen=4 variant)
// ============================================================================

/// Interleaved GEMV for Q4_0x4 weights with Q8_0 input
/// This version processes 4 elements per column per iteration (blocklen=4)
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemv_q4_0_4x4_q8_0(
    weight: &[BlockQ4_0x4],
    input: &[BlockQ8_0],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
) {
    const QK: usize = 32;
    const NCOLS_INTERLEAVED: usize = 4;
    const BLOCKLEN: usize = 4;

    let nb = in_features / QK;
    assert!(
        out_features % NCOLS_INTERLEAVED == 0,
        "out_features must be multiple of 4"
    );
    assert!(nb > 0, "in_features must be multiple of 32");

    let n_col_groups = out_features / NCOLS_INTERLEAVED;

    for x in 0..n_col_groups {
        let q4_ptr = weight.as_ptr().add(x * nb);

        let mut acc_f32 = vdupq_n_f32(0.0f32);

        for l in 0..nb {
            let q4 = &*q4_ptr.add(l);
            let q8 = &input[l];

            // Load 4 scales
            let d_arr: [f32; 4] = [
                fp16_to_fp32(q4.d[0]),
                fp16_to_fp32(q4.d[1]),
                fp16_to_fp32(q4.d[2]),
                fp16_to_fp32(q4.d[3]),
            ];
            let q4_d = vld1q_f32(d_arr.as_ptr());
            let q8_d = vdupq_n_f32(fp16_to_fp32(q8.d));
            let scale = vmulq_f32(q4_d, q8_d);

            // Load 64 bytes of Q4 data as 4 x 16 bytes
            let b0 = vld1q_s8(q4.qs.as_ptr() as *const i8);
            let b1 = vld1q_s8(q4.qs.as_ptr().add(16) as *const i8);
            let b2 = vld1q_s8(q4.qs.as_ptr().add(32) as *const i8);
            let b3 = vld1q_s8(q4.qs.as_ptr().add(48) as *const i8);

            // Load Q8 input (32 int8 values split into two halves)
            let a0 = vld1q_s8(q8.qs.as_ptr());
            let a1 = vld1q_s8(q8.qs.as_ptr().add(16));

            // Process low nibbles (elements 0-15)
            // b0 << 4 extracts low nibbles and shifts them to high nibble position
            // The signed int8 interpretation gives correct values due to XOR during repack
            let b0_lo = vshlq_n_s8(b0, 4);
            let b1_lo = vshlq_n_s8(b1, 4);
            let b2_lo = vshlq_n_s8(b2, 4);
            let b3_lo = vshlq_n_s8(b3, 4);

            // Compute dot products for low nibbles with a0 using lane operations
            let mut acc_lo = vdupq_n_s32(0);
            acc_lo = vdotq_laneq_s32(acc_lo, b0_lo, a0, 0);
            acc_lo = vdotq_laneq_s32(acc_lo, b1_lo, a0, 1);
            acc_lo = vdotq_laneq_s32(acc_lo, b2_lo, a0, 2);
            acc_lo = vdotq_laneq_s32(acc_lo, b3_lo, a0, 3);

            // Process high nibbles (elements 16-31)
            // b0 & 0xF0 extracts high nibbles
            let b0_hi = vreinterpretq_s8_u8(vandq_u8(
                vreinterpretq_u8_s8(b0),
                vdupq_n_u8(0xF0),
            ));
            let b1_hi = vreinterpretq_s8_u8(vandq_u8(
                vreinterpretq_u8_s8(b1),
                vdupq_n_u8(0xF0),
            ));
            let b2_hi = vreinterpretq_s8_u8(vandq_u8(
                vreinterpretq_u8_s8(b2),
                vdupq_n_u8(0xF0),
            ));
            let b3_hi = vreinterpretq_s8_u8(vandq_u8(
                vreinterpretq_u8_s8(b3),
                vdupq_n_u8(0xF0),
            ));

            // Compute dot products for high nibbles with a1
            let mut acc_hi = vdupq_n_s32(0);
            acc_hi = vdotq_laneq_s32(acc_hi, b0_hi, a1, 0);
            acc_hi = vdotq_laneq_s32(acc_hi, b1_hi, a1, 1);
            acc_hi = vdotq_laneq_s32(acc_hi, b2_hi, a1, 2);
            acc_hi = vdotq_laneq_s32(acc_hi, b3_hi, a1, 3);

            // Combine results and convert to float with scale factor of 16
            // This is equivalent to dividing by 16
            let acc_total = vaddq_s32(acc_lo, acc_hi);
            let acc_float = vcvtq_n_f32_s32(acc_total, 4);

            // Accumulate with scales
            acc_f32 = vmlaq_f32(acc_f32, acc_float, scale);
        }

        vst1q_f32(output.as_mut_ptr().add(x * NCOLS_INTERLEAVED), acc_f32);
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemv_q4_0_4x4_q8_0(
    _weight: &[BlockQ4_0x4],
    _input: &[BlockQ8_0],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
) {
    unimplemented!("GEMV requires aarch64 with DOTPROD");
}

// ============================================================================
// Q8_0 Interleaved GEMV
// ============================================================================

/// Interleaved GEMV for Q8_0x4 weights with Q8_0 input
/// Direct int8 x int8 dot product, no nibble unpacking needed
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemv_q8_0_4x4_q8_0(
    weight: &[BlockQ8_0x4],
    input: &[BlockQ8_0],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
) {
    const QK: usize = 32;
    const NCOLS_INTERLEAVED: usize = 4;

    let nb = in_features / QK;
    assert!(
        out_features % NCOLS_INTERLEAVED == 0,
        "out_features must be multiple of 4"
    );
    assert!(nb > 0, "in_features must be multiple of 32");

    let n_col_groups = out_features / NCOLS_INTERLEAVED;

    for x in 0..n_col_groups {
        let w_ptr = weight.as_ptr().add(x * nb);
        let mut acc_f32 = vdupq_n_f32(0.0f32);

        for l in 0..nb {
            let w = &*w_ptr.add(l);
            let q8 = &input[l];

            // Load 4 scales for weight
            let d_arr: [f32; 4] = [
                fp16_to_fp32(w.d[0]),
                fp16_to_fp32(w.d[1]),
                fp16_to_fp32(w.d[2]),
                fp16_to_fp32(w.d[3]),
            ];
            let w_d = vld1q_f32(d_arr.as_ptr());
            let q8_d = vdupq_n_f32(fp16_to_fp32(q8.d));
            let scale = vmulq_f32(w_d, q8_d);

            // Load weight Q8 data (128 bytes = 4 columns x 32 values)
            // Layout: interleaved with 4-byte granularity for blocklen=4
            // Load as 4 vectors for low 16 elements and 4 vectors for high 16 elements
            let w_low_0 = vld1q_s8(w.qs.as_ptr());
            let w_low_1 = vld1q_s8(w.qs.as_ptr().add(16));
            let w_low_2 = vld1q_s8(w.qs.as_ptr().add(32));
            let w_low_3 = vld1q_s8(w.qs.as_ptr().add(48));
            let w_high_0 = vld1q_s8(w.qs.as_ptr().add(64));
            let w_high_1 = vld1q_s8(w.qs.as_ptr().add(80));
            let w_high_2 = vld1q_s8(w.qs.as_ptr().add(96));
            let w_high_3 = vld1q_s8(w.qs.as_ptr().add(112));

            // Load input Q8 values
            let i0 = vld1q_s8(q8.qs.as_ptr());
            let i1 = vld1q_s8(q8.qs.as_ptr().add(16));

            // Compute dot products using lane operations
            // Each lane of the input is replicated for the dot product
            let mut acc = vdupq_n_s32(0);
            acc = vdotq_laneq_s32(acc, w_low_0, i0, 0);
            acc = vdotq_laneq_s32(acc, w_low_1, i0, 1);
            acc = vdotq_laneq_s32(acc, w_low_2, i0, 2);
            acc = vdotq_laneq_s32(acc, w_low_3, i0, 3);
            acc = vdotq_laneq_s32(acc, w_high_0, i1, 0);
            acc = vdotq_laneq_s32(acc, w_high_1, i1, 1);
            acc = vdotq_laneq_s32(acc, w_high_2, i1, 2);
            acc = vdotq_laneq_s32(acc, w_high_3, i1, 3);

            // Convert to float and accumulate
            acc_f32 = vmlaq_f32(acc_f32, vcvtq_f32_s32(acc), scale);
        }

        vst1q_f32(output.as_mut_ptr().add(x * NCOLS_INTERLEAVED), acc_f32);
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemv_q8_0_4x4_q8_0(
    _weight: &[BlockQ8_0x4],
    _input: &[BlockQ8_0],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
) {
    unimplemented!("GEMV requires aarch64 with DOTPROD");
}

// ============================================================================
// IQ4_NL_4x4 Interleaved GEMV
// ============================================================================

/// Interleaved GEMV for IQ4_NLx4 weights with Q8_0 input
/// IQ4_NL uses non-linear 4-bit quantization with a lookup table
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemv_iq4_nl_4x4_q8_0(
    weight: &[BlockIQ4NLx4],
    input: &[BlockQ8_0],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
) {
    const QK: usize = 32;
    const NCOLS_INTERLEAVED: usize = 4;

    let nb = in_features / QK;
    assert!(
        out_features % NCOLS_INTERLEAVED == 0,
        "out_features must be multiple of 4"
    );
    assert!(nb > 0, "in_features must be multiple of 32");

    let n_col_groups = out_features / NCOLS_INTERLEAVED;

    let m4b = vdupq_n_u8(0x0f);

    for x in 0..n_col_groups {
        let q4_ptr = weight.as_ptr().add(x * nb);
        let mut acc_f32 = vdupq_n_f32(0.0f32);

        for l in 0..nb {
            let q4 = &*q4_ptr.add(l);
            let q8 = &input[l];

            // Load 4 scales
            let d_arr: [f32; 4] = [
                fp16_to_fp32(q4.d[0]),
                fp16_to_fp32(q4.d[1]),
                fp16_to_fp32(q4.d[2]),
                fp16_to_fp32(q4.d[3]),
            ];
            let q4_d = vld1q_f32(d_arr.as_ptr());
            let q8_d = vdupq_n_f32(fp16_to_fp32(q8.d));
            let scale = vmulq_f32(q4_d, q8_d);

            // Load 64 bytes of Q4 data
            let b0 = vld1q_s8(q4.qs.as_ptr() as *const i8);
            let b1 = vld1q_s8(q4.qs.as_ptr().add(16) as *const i8);
            let b2 = vld1q_s8(q4.qs.as_ptr().add(32) as *const i8);
            let b3 = vld1q_s8(q4.qs.as_ptr().add(48) as *const i8);

            // Load Q8 input
            let a0 = vld1q_s8(q8.qs.as_ptr());
            let a1 = vld1q_s8(q8.qs.as_ptr().add(16));

            // For IQ4_NL, we need to look up the 4-bit values in a table
            // The lookup table converts 4-bit indices to signed int8 values
            let values = vld1q_s8(KVALUES_IQ4NL_I8.as_ptr());

            // Extract low nibbles and look up values
            let idx0_lo = vandq_u8(vreinterpretq_u8_s8(b0), m4b);
            let idx1_lo = vandq_u8(vreinterpretq_u8_s8(b1), m4b);
            let idx2_lo = vandq_u8(vreinterpretq_u8_s8(b2), m4b);
            let idx3_lo = vandq_u8(vreinterpretq_u8_s8(b3), m4b);

            // Use lookup table (vqtbl1q_s8) to convert indices to values
            let v0_lo = vqtbl1q_s8(values, idx0_lo);
            let v1_lo = vqtbl1q_s8(values, idx1_lo);
            let v2_lo = vqtbl1q_s8(values, idx2_lo);
            let v3_lo = vqtbl1q_s8(values, idx3_lo);

            // Extract high nibbles and look up values
            let idx0_hi = vshrq_n_u8(vreinterpretq_u8_s8(b0), 4);
            let idx1_hi = vshrq_n_u8(vreinterpretq_u8_s8(b1), 4);
            let idx2_hi = vshrq_n_u8(vreinterpretq_u8_s8(b2), 4);
            let idx3_hi = vshrq_n_u8(vreinterpretq_u8_s8(b3), 4);

            let v0_hi = vqtbl1q_s8(values, idx0_hi);
            let v1_hi = vqtbl1q_s8(values, idx1_hi);
            let v2_hi = vqtbl1q_s8(values, idx2_hi);
            let v3_hi = vqtbl1q_s8(values, idx3_hi);

            // Compute dot products using lane operations
            let mut acc_lo = vdupq_n_s32(0);
            acc_lo = vdotq_laneq_s32(acc_lo, v0_lo, a0, 0);
            acc_lo = vdotq_laneq_s32(acc_lo, v1_lo, a0, 1);
            acc_lo = vdotq_laneq_s32(acc_lo, v2_lo, a0, 2);
            acc_lo = vdotq_laneq_s32(acc_lo, v3_lo, a0, 3);

            let mut acc_hi = vdupq_n_s32(0);
            acc_hi = vdotq_laneq_s32(acc_hi, v0_hi, a1, 0);
            acc_hi = vdotq_laneq_s32(acc_hi, v1_hi, a1, 1);
            acc_hi = vdotq_laneq_s32(acc_hi, v2_hi, a1, 2);
            acc_hi = vdotq_laneq_s32(acc_hi, v3_hi, a1, 3);

            // Combine results
            let acc_total = vaddq_s32(acc_lo, acc_hi);

            // Convert to float and accumulate
            acc_f32 = vmlaq_f32(acc_f32, vcvtq_f32_s32(acc_total), scale);
        }

        vst1q_f32(output.as_mut_ptr().add(x * NCOLS_INTERLEAVED), acc_f32);
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemv_iq4_nl_4x4_q8_0(
    _weight: &[BlockIQ4NLx4],
    _input: &[BlockQ8_0],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
) {
    unimplemented!("GEMV requires aarch64 with DOTPROD");
}

// ============================================================================
// Q1_0 Interleaved GEMV (1-bit quantization)
// ============================================================================

/// Interleaved GEMV for Q1_0x4 weights with Q8_0 input
/// 1-bit quantization: each bit represents +1 or -1
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemv_q1_0_4x4_q8_0(
    weight: &[BlockQ1_0x4],
    input: &[BlockQ8_0],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
) {
    const QK: usize = QK1_0;
    const NCOLS_INTERLEAVED: usize = 4;
    const BLOCKLEN: usize = 4;

    let nb = in_features / QK;
    assert!(
        out_features % NCOLS_INTERLEAVED == 0,
        "out_features must be multiple of 4"
    );
    assert!(nb > 0, "in_features must be multiple of 32");

    let n_col_groups = out_features / NCOLS_INTERLEAVED;

    for x in 0..n_col_groups {
        let q1_ptr = weight.as_ptr().add(x * nb);
        let mut sumf = [0.0f32; NCOLS_INTERLEAVED];

        for l in 0..nb {
            let q1 = &*q1_ptr.add(l);
            let q8 = &input[l];

            let q8_d = fp16_to_fp32(q8.d);

            // Load Q1_0 scales
            let d: [f32; 4] = [
                fp16_to_fp32(q1.d[0]),
                fp16_to_fp32(q1.d[1]),
                fp16_to_fp32(q1.d[2]),
                fp16_to_fp32(q1.d[3]),
            ];

            // Q1_0 has 32 values per block, encoded as 4 bytes (32 bits)
            // Q8_0 has 32 values per block
            for k in 0..(QK / QK4_0) {
                let q8_blk = &input[l * (QK / QK4_0) + k];
                let q8_d_blk = fp16_to_fp32(q8_blk.d);

                // Process each tile (4 values)
                for tile in 0..(QK4_0 / 4) {
                    let bits_lo = q1.qs[k * 16 + 2 * tile];
                    let bits_hi = q1.qs[k * 16 + 2 * tile + 1];

                    for p in 0..4 {
                        let q = q8_blk.qs[tile * 4 + p] as f32;

                        // Each bit represents +1 or -1
                        // Bits layout: bits_lo has col0 bits 0-3, col1 bits 4-7
                        //              bits_hi has col2 bits 0-3, col3 bits 4-7
                        sumf[0] += if (bits_lo & (1u8 << p)) != 0 {
                            d[0] * q8_d_blk * q
                        } else {
                            -d[0] * q8_d_blk * q
                        };
                        sumf[1] += if (bits_lo & (1u8 << (4 + p))) != 0 {
                            d[1] * q8_d_blk * q
                        } else {
                            -d[1] * q8_d_blk * q
                        };
                        sumf[2] += if (bits_hi & (1u8 << p)) != 0 {
                            d[2] * q8_d_blk * q
                        } else {
                            -d[2] * q8_d_blk * q
                        };
                        sumf[3] += if (bits_hi & (1u8 << (4 + p))) != 0 {
                            d[3] * q8_d_blk * q
                        } else {
                            -d[3] * q8_d_blk * q
                        };
                    }
                }
            }
        }

        for j in 0..NCOLS_INTERLEAVED {
            output[x * NCOLS_INTERLEAVED + j] = sumf[j];
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemv_q1_0_4x4_q8_0(
    _weight: &[BlockQ1_0x4],
    _input: &[BlockQ8_0],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
) {
    unimplemented!("GEMV requires aarch64 with DOTPROD");
}

/// Interleaved GEMV for Q1_0x4 weights with Q8_0 input (blocklen=8)
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemv_q1_0_4x8_q8_0(
    weight: &[BlockQ1_0x4],
    input: &[BlockQ8_0],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
) {
    const QK: usize = QK1_0;
    const NCOLS_INTERLEAVED: usize = 4;
    const BLOCKLEN: usize = 8;

    let nb = in_features / QK;
    assert!(
        out_features % NCOLS_INTERLEAVED == 0,
        "out_features must be multiple of 4"
    );
    assert!(nb > 0, "in_features must be multiple of 32");

    let n_col_groups = out_features / NCOLS_INTERLEAVED;

    for x in 0..n_col_groups {
        let q1_ptr = weight.as_ptr().add(x * nb);
        let mut sumf = [0.0f32; NCOLS_INTERLEAVED];

        for l in 0..nb {
            let q1 = &*q1_ptr.add(l);

            let d: [f32; 4] = [
                fp16_to_fp32(q1.d[0]),
                fp16_to_fp32(q1.d[1]),
                fp16_to_fp32(q1.d[2]),
                fp16_to_fp32(q1.d[3]),
            ];

            for k in 0..(QK / BLOCKLEN) {
                let q8_blk_idx = l * (QK / QK4_0) + k / (QK4_0 / BLOCKLEN);
                let q8_blk = &input[q8_blk_idx];
                let q8_d = fp16_to_fp32(q8_blk.d);
                let q_offset = (k % (QK4_0 / BLOCKLEN)) * BLOCKLEN;

                // For blocklen=8, each column has its own byte
                let bits0 = q1.qs[k * NCOLS_INTERLEAVED];
                let bits1 = q1.qs[k * NCOLS_INTERLEAVED + 1];
                let bits2 = q1.qs[k * NCOLS_INTERLEAVED + 2];
                let bits3 = q1.qs[k * NCOLS_INTERLEAVED + 3];

                for p in 0..BLOCKLEN {
                    let q = q8_blk.qs[q_offset + p] as f32;

                    sumf[0] += if (bits0 & (1u8 << p)) != 0 {
                        d[0] * q8_d * q
                    } else {
                        -d[0] * q8_d * q
                    };
                    sumf[1] += if (bits1 & (1u8 << p)) != 0 {
                        d[1] * q8_d * q
                    } else {
                        -d[1] * q8_d * q
                    };
                    sumf[2] += if (bits2 & (1u8 << p)) != 0 {
                        d[2] * q8_d * q
                    } else {
                        -d[2] * q8_d * q
                    };
                    sumf[3] += if (bits3 & (1u8 << p)) != 0 {
                        d[3] * q8_d * q
                    } else {
                        -d[3] * q8_d * q
                    };
                }
            }
        }

        for j in 0..NCOLS_INTERLEAVED {
            output[x * NCOLS_INTERLEAVED + j] = sumf[j];
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemv_q1_0_4x8_q8_0(
    _weight: &[BlockQ1_0x4],
    _input: &[BlockQ8_0],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
) {
    unimplemented!("GEMV requires aarch64 with DOTPROD");
}

// ============================================================================
// Q8_0 Interleaved GEMV (blocklen=8)
// ============================================================================

/// Interleaved GEMV for Q8_0x4 weights with Q8_0 input (blocklen=8)
/// Direct int8 x int8 matrix multiplication
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemv_q8_0_4x8_q8_0(
    weight: &[BlockQ8_0x4],
    input: &[BlockQ8_0],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
) {
    const QK: usize = 32;
    const NCOLS_INTERLEAVED: usize = 4;
    const BLOCKLEN: usize = 8;

    let nb = in_features / QK;
    assert!(
        out_features % NCOLS_INTERLEAVED == 0,
        "out_features must be multiple of 4"
    );
    assert!(nb > 0, "in_features must be multiple of 32");

    let n_col_groups = out_features / NCOLS_INTERLEAVED;

    for x in 0..n_col_groups {
        let q8w_ptr = weight.as_ptr().add(x * nb);
        let mut sumf = [0.0f32; NCOLS_INTERLEAVED];

        for l in 0..nb {
            let q8w = &*q8w_ptr.add(l);
            let q8i = &input[l];

            let q8i_d = fp16_to_fp32(q8i.d);

            let d: [f32; 4] = [
                fp16_to_fp32(q8w.d[0]),
                fp16_to_fp32(q8w.d[1]),
                fp16_to_fp32(q8w.d[2]),
                fp16_to_fp32(q8w.d[3]),
            ];

            for k in 0..(QK / BLOCKLEN) {
                for j in 0..NCOLS_INTERLEAVED {
                    let mut sumi: i32 = 0;
                    for i in 0..BLOCKLEN {
                        let v0 = q8w.qs[k * NCOLS_INTERLEAVED * BLOCKLEN
                            + j * BLOCKLEN
                            + i] as i32;
                        sumi += v0 * (q8i.qs[k * BLOCKLEN + i] as i32);
                    }
                    sumf[j] += sumi as f32 * d[j] * q8i_d;
                }
            }
        }

        for j in 0..NCOLS_INTERLEAVED {
            output[x * NCOLS_INTERLEAVED + j] = sumf[j];
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemv_q8_0_4x8_q8_0(
    _weight: &[BlockQ8_0x4],
    _input: &[BlockQ8_0],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
) {
    unimplemented!("GEMV requires aarch64 with DOTPROD");
}

// ============================================================================
// Q2_K Interleaved GEMV
// ============================================================================

/// Interleaved GEMV for Q2_K weights with Q8_K input
/// 2-bit quantization with scale and min correction
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemv_q2_k_x8_q8_k(
    weight: &[BlockQ2_Kx8],
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
) {
    let nb = in_features / QK_K;
    assert!(out_features % 8 == 0, "out_features must be multiple of 8");
    assert!(nb > 0, "in_features must be multiple of QK_K");

    let n_col_groups = out_features / 8;

    for x in 0..n_col_groups {
        let q2_ptr = weight.as_ptr().add(x * nb);

        let mut sumf = [0.0f32; 8];
        let mut sum_minf = [0.0f32; 8];

        for l in 0..nb {
            let q2 = &*q2_ptr.add(l);
            let q8 = &input[l];

            // Process each sub-block
            for k in 0..(QK_K / 32) {
                let scales_0 = q2.scales.as_ptr().add((k / 4) * 64);
                let scales_1 = q2.scales.as_ptr().add((k / 4) * 64 + 16);
                let scales_2 = q2.scales.as_ptr().add((k / 4) * 64 + 32);
                let scales_3 = q2.scales.as_ptr().add((k / 4) * 64 + 48);

                for j in 0..8 {
                    let mut sumi: i32 = 0;
                    let offset = ((k / 2) % 2) + j * 2;

                    for i in 0..8 {
                        let q_byte = q2.qs[k * 8 * 8 + j * 8 + i];
                        let v0 = (q_byte & 3) as i32;
                        let v1 = ((q_byte >> 2) & 3) as i32;
                        let v2 = ((q_byte >> 4) & 3) as i32;
                        let v3 = ((q_byte >> 6) & 3) as i32;

                        let q8_base = (k >> 2) * 128 + (k % 4) * 8 + i;
                        sumi += v0
                            * (q8.qs[q8_base] as i32)
                            * ((*scales_0.add(offset) & 0xF) as i32);
                        sumi += v1
                            * (q8.qs[q8_base + 32] as i32)
                            * ((*scales_1.add(offset) & 0xF) as i32);
                        sumi += v2
                            * (q8.qs[q8_base + 64] as i32)
                            * ((*scales_2.add(offset) & 0xF) as i32);
                        sumi += v3
                            * (q8.qs[q8_base + 96] as i32)
                            * ((*scales_3.add(offset) & 0xF) as i32);
                    }

                    sumf[j] += sumi as f32 * fp16_to_fp32(q2.d[j]) * q8.d;
                }
            }

            // Apply min correction
            for sb in 0..8 {
                let mins = q2.scales.as_ptr().add(sb * 16);
                for j in 0..8 {
                    sum_minf[j] += (((*mins.add(j * 2) >> 4) as f32)
                        * q8.bsums[sb * 2] as f32
                        + ((*mins.add(j * 2 + 1) >> 4) as f32)
                            * q8.bsums[sb * 2 + 1] as f32)
                        * fp16_to_fp32(q2.dmin[j])
                        * q8.d;
                }
            }
        }

        for j in 0..8 {
            output[x * 8 + j] = sumf[j] - sum_minf[j];
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemv_q2_k_x8_q8_k(
    _weight: &[BlockQ2_Kx8],
    _input: &[BlockQ8_K],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
) {
    unimplemented!("GEMV requires aarch64 with DOTPROD");
}

// ============================================================================
// Additional GEMV functions (8x4 and 8x8 blocklen variants)
// ============================================================================

/// Q4_K 8x4 GEMV (blocklen=4, uses standard Q8_K input)
#[cfg(target_arch = "aarch64")]
pub fn gemv_q4_k_8x4_q8_k(
    weight: &[BlockQ4_Kx8],
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
) {
    const BLOCKLEN: usize = 4;
    const NCOLS: usize = 8;

    assert!(out_features % NCOLS == 0);
    assert!(in_features % QK_K == 0);

    let nb = in_features / QK_K;
    let nc = out_features / NCOLS;

    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    unsafe {
        for x in 0..nc {
            let b_ptr = weight.as_ptr().add(x * nb);
            let mut sumf: [f32; 8] = [0.0; 8];
            let mut sum_minf: [f32; 8] = [0.0; 8];

            for l in 0..nb {
                let q4 = &*b_ptr.add(l);
                let q8 = &input[l];

                // Decode scales for 8 sub-blocks
                let mut utmp: [u32; 32] = [0; 32];
                for sb in 0..8 {
                    std::ptr::copy_nonoverlapping(
                        q4.scales.as_ptr().add(sb * 12),
                        utmp.as_mut_ptr().add(sb * 4) as *mut u8,
                        12,
                    );
                    utmp[sb * 4 + 3] = ((utmp[sb * 4 + 2] >> 4) & KMASK2)
                        | (((utmp[sb * 4 + 1] >> 6) & KMASK3) << 4);
                    let uaux_0 = utmp[sb * 4 + 1] & KMASK1;
                    utmp[sb * 4 + 1] = (utmp[sb * 4 + 2] & KMASK2)
                        | (((utmp[sb * 4 + 0] >> 6) & KMASK3) << 4);
                    utmp[sb * 4 + 2] = uaux_0;
                    utmp[sb * 4 + 0] &= KMASK1;
                }

                for k in 0..(QK_K / (2 * BLOCKLEN)) {
                    let scales_0 = utmp.as_ptr() as *const u8;
                    let scales_0 = scales_0.add((k / 8) * 32);
                    let scales_1 = scales_0.add(16);

                    for j in 0..NCOLS {
                        let mut sumi: i32 = 0;
                        for i in 0..BLOCKLEN {
                            let qs_idx =
                                k * NCOLS * BLOCKLEN + j * BLOCKLEN + i;
                            let q_byte = q4.qs[qs_idx];

                            let v0 = (q_byte & 0xF) as i32;
                            let v1 = (q_byte >> 4) as i32;

                            let a_idx = (k / 8) * 64 + (k % 8) * BLOCKLEN + i;
                            sumi += v0
                                * (q8.qs[a_idx] as i32)
                                * (*scales_0.add(j) as i32);
                            sumi += v1
                                * (q8.qs[a_idx + 32] as i32)
                                * (*scales_1.add(j) as i32);
                        }
                        sumf[j] += sumi as f32 * fp16_to_fp32(q4.d[j]) * q8.d;
                    }
                }

                // Apply min correction
                for sb in 0..8 {
                    let mins = utmp.as_ptr() as *const u8;
                    let mins = mins.add(8 + sb * 16);
                    for j in 0..NCOLS {
                        sum_minf[j] += (*mins.add(j) as f32)
                            * (q8.bsums[sb * 2] + q8.bsums[sb * 2 + 1]) as f32
                            * fp16_to_fp32(q4.dmin[j])
                            * q8.d;
                    }
                }
            }

            for j in 0..NCOLS {
                output[x * NCOLS + j] = sumf[j] - sum_minf[j];
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemv_q4_k_8x4_q8_k(
    _weight: &[BlockQ4_Kx8],
    _input: &[BlockQ8_K],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
) {
    unimplemented!("GEMV requires aarch64 with DOTPROD");
}

/// Q4_K 8x8 GEMV (blocklen=8, uses standard Q8_K input)
#[cfg(target_arch = "aarch64")]
pub fn gemv_q4_k_8x8_q8_k(
    weight: &[BlockQ4_Kx8],
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
) {
    const BLOCKLEN: usize = 8;
    const NCOLS: usize = 8;

    assert!(out_features % NCOLS == 0);
    assert!(in_features % QK_K == 0);

    let nb = in_features / QK_K;
    let nc = out_features / NCOLS;

    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    unsafe {
        for x in 0..nc {
            let b_ptr = weight.as_ptr().add(x * nb);
            let mut sumf: [f32; 8] = [0.0; 8];
            let mut sum_minf: [f32; 8] = [0.0; 8];

            for l in 0..nb {
                let q4 = &*b_ptr.add(l);
                let q8 = &input[l];

                let mut utmp: [u32; 32] = [0; 32];
                for sb in 0..8 {
                    std::ptr::copy_nonoverlapping(
                        q4.scales.as_ptr().add(sb * 12),
                        utmp.as_mut_ptr().add(sb * 4) as *mut u8,
                        12,
                    );
                    utmp[sb * 4 + 3] = ((utmp[sb * 4 + 2] >> 4) & KMASK2)
                        | (((utmp[sb * 4 + 1] >> 6) & KMASK3) << 4);
                    let uaux_0 = utmp[sb * 4 + 1] & KMASK1;
                    utmp[sb * 4 + 1] = (utmp[sb * 4 + 2] & KMASK2)
                        | (((utmp[sb * 4 + 0] >> 6) & KMASK3) << 4);
                    utmp[sb * 4 + 2] = uaux_0;
                    utmp[sb * 4 + 0] &= KMASK1;
                }

                for k in 0..(QK_K / (2 * BLOCKLEN)) {
                    let scales_0 = utmp.as_ptr() as *const u8;
                    let scales_0 = scales_0.add((k / 4) * 32);
                    let scales_1 = scales_0.add(16);

                    for j in 0..NCOLS {
                        let mut sumi: i32 = 0;
                        for i in 0..BLOCKLEN {
                            let qs_idx =
                                k * NCOLS * BLOCKLEN + j * BLOCKLEN + i;
                            let q_byte = q4.qs[qs_idx];

                            let v0 = (q_byte & 0xF) as i32;
                            let v1 = (q_byte >> 4) as i32;

                            let a_idx = (k >> 2) * 64 + (k % 4) * BLOCKLEN + i;
                            sumi += v0
                                * (q8.qs[a_idx] as i32)
                                * (*scales_0.add(j) as i32);
                            sumi += v1
                                * (q8.qs[a_idx + 32] as i32)
                                * (*scales_1.add(j) as i32);
                        }
                        sumf[j] += sumi as f32 * fp16_to_fp32(q4.d[j]) * q8.d;
                    }
                }

                for sb in 0..8 {
                    let mins = utmp.as_ptr() as *const u8;
                    let mins = mins.add(8 + sb * 16);
                    for j in 0..NCOLS {
                        sum_minf[j] += (*mins.add(j) as f32)
                            * (q8.bsums[sb * 2] + q8.bsums[sb * 2 + 1]) as f32
                            * fp16_to_fp32(q4.dmin[j])
                            * q8.d;
                    }
                }
            }

            for j in 0..NCOLS {
                output[x * NCOLS + j] = sumf[j] - sum_minf[j];
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemv_q4_k_8x8_q8_k(
    _weight: &[BlockQ4_Kx8],
    _input: &[BlockQ8_K],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
) {
    unimplemented!("GEMV requires aarch64 with DOTPROD");
}

/// Q5_K 8x4 GEMV (blocklen=4)
#[cfg(target_arch = "aarch64")]
pub fn gemv_q5_k_8x4_q8_k(
    weight: &[BlockQ5_Kx8],
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
) {
    const BLOCKLEN: usize = 4;
    const NCOLS: usize = 8;

    assert!(out_features % NCOLS == 0);
    assert!(in_features % QK_K == 0);

    let nb = in_features / QK_K;
    let nc = out_features / NCOLS;

    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    unsafe {
        for x in 0..nc {
            let b_ptr = weight.as_ptr().add(x * nb);
            let mut sumf: [f32; 8] = [0.0; 8];
            let mut sum_minf: [f32; 8] = [0.0; 8];

            for l in 0..nb {
                let q5 = &*b_ptr.add(l);
                let q8 = &input[l];

                let mut utmp: [u32; 32] = [0; 32];
                for sb in 0..8 {
                    std::ptr::copy_nonoverlapping(
                        q5.scales.as_ptr().add(sb * 12),
                        utmp.as_mut_ptr().add(sb * 4) as *mut u8,
                        12,
                    );
                    utmp[sb * 4 + 3] = ((utmp[sb * 4 + 2] >> 4) & KMASK2)
                        | (((utmp[sb * 4 + 1] >> 6) & KMASK3) << 4);
                    let uaux_0 = utmp[sb * 4 + 1] & KMASK1;
                    utmp[sb * 4 + 1] = (utmp[sb * 4 + 2] & KMASK2)
                        | (((utmp[sb * 4 + 0] >> 6) & KMASK3) << 4);
                    utmp[sb * 4 + 2] = uaux_0;
                    utmp[sb * 4 + 0] &= KMASK1;
                }

                for k in 0..(QK_K / (2 * BLOCKLEN)) {
                    let scales_0 = utmp.as_ptr() as *const u8;
                    let scales_0 = scales_0.add((k / 8) * 32);
                    let scales_1 = scales_0.add(16);

                    for j in 0..NCOLS {
                        let mut sumi: i32 = 0;
                        for i in 0..BLOCKLEN {
                            let qs_idx =
                                k * NCOLS * BLOCKLEN + j * BLOCKLEN + i;
                            let q_byte = q5.qs[qs_idx];

                            let v0 = (q_byte & 0xF) as i32;
                            let v1 = (q_byte >> 4) as i32;

                            // Get high bit for 5-bit value
                            let bit_idx = qs_idx;
                            let qh_idx = bit_idx / 8;
                            let qh_bit = bit_idx % 8;
                            let high_bit =
                                if (q5.qh[qh_idx] & (1u8 << qh_bit)) != 0 {
                                    16
                                } else {
                                    0
                                };

                            let v0 = v0 | high_bit;
                            let v1 = v1 | (high_bit >> 4);

                            let a_idx = (k / 8) * 64 + (k % 8) * BLOCKLEN + i;
                            sumi += v0
                                * (q8.qs[a_idx] as i32)
                                * (*scales_0.add(j) as i32);
                            sumi += v1
                                * (q8.qs[a_idx + 32] as i32)
                                * (*scales_1.add(j) as i32);
                        }
                        sumf[j] += sumi as f32 * fp16_to_fp32(q5.d[j]) * q8.d;
                    }
                }

                for sb in 0..8 {
                    let mins = utmp.as_ptr() as *const u8;
                    let mins = mins.add(8 + sb * 16);
                    for j in 0..NCOLS {
                        sum_minf[j] += (*mins.add(j) as f32)
                            * (q8.bsums[sb * 2] + q8.bsums[sb * 2 + 1]) as f32
                            * fp16_to_fp32(q5.dmin[j])
                            * q8.d;
                    }
                }
            }

            for j in 0..NCOLS {
                output[x * NCOLS + j] = sumf[j] - sum_minf[j];
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemv_q5_k_8x4_q8_k(
    _weight: &[BlockQ5_Kx8],
    _input: &[BlockQ8_K],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
) {
    unimplemented!("GEMV requires aarch64 with DOTPROD");
}

/// Q5_K 8x8 GEMV (blocklen=8)
#[cfg(target_arch = "aarch64")]
pub fn gemv_q5_k_8x8_q8_k(
    weight: &[BlockQ5_Kx8],
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
) {
    const BLOCKLEN: usize = 8;
    const NCOLS: usize = 8;

    assert!(out_features % NCOLS == 0);
    assert!(in_features % QK_K == 0);

    let nb = in_features / QK_K;
    let nc = out_features / NCOLS;

    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    unsafe {
        for x in 0..nc {
            let b_ptr = weight.as_ptr().add(x * nb);
            let mut sumf: [f32; 8] = [0.0; 8];
            let mut sum_minf: [f32; 8] = [0.0; 8];

            for l in 0..nb {
                let q5 = &*b_ptr.add(l);
                let q8 = &input[l];

                let mut utmp: [u32; 32] = [0; 32];
                for sb in 0..8 {
                    std::ptr::copy_nonoverlapping(
                        q5.scales.as_ptr().add(sb * 12),
                        utmp.as_mut_ptr().add(sb * 4) as *mut u8,
                        12,
                    );
                    utmp[sb * 4 + 3] = ((utmp[sb * 4 + 2] >> 4) & KMASK2)
                        | (((utmp[sb * 4 + 1] >> 6) & KMASK3) << 4);
                    let uaux_0 = utmp[sb * 4 + 1] & KMASK1;
                    utmp[sb * 4 + 1] = (utmp[sb * 4 + 2] & KMASK2)
                        | (((utmp[sb * 4 + 0] >> 6) & KMASK3) << 4);
                    utmp[sb * 4 + 2] = uaux_0;
                    utmp[sb * 4 + 0] &= KMASK1;
                }

                for k in 0..(QK_K / (2 * BLOCKLEN)) {
                    let scales_0 = utmp.as_ptr() as *const u8;
                    let scales_0 = scales_0.add((k / 4) * 32);
                    let scales_1 = scales_0.add(16);

                    for j in 0..NCOLS {
                        let mut sumi: i32 = 0;
                        for i in 0..BLOCKLEN {
                            let qs_idx =
                                k * NCOLS * BLOCKLEN + j * BLOCKLEN + i;
                            let q_byte = q5.qs[qs_idx];

                            let v0 = (q_byte & 0xF) as i32;
                            let v1 = (q_byte >> 4) as i32;

                            let bit_idx = qs_idx;
                            let qh_idx = bit_idx / 8;
                            let qh_bit = bit_idx % 8;
                            let high_bit =
                                if (q5.qh[qh_idx] & (1u8 << qh_bit)) != 0 {
                                    16
                                } else {
                                    0
                                };

                            let v0 = v0 | high_bit;
                            let v1 = v1 | (high_bit >> 4);

                            let a_idx = (k >> 2) * 64 + (k % 4) * BLOCKLEN + i;
                            sumi += v0
                                * (q8.qs[a_idx] as i32)
                                * (*scales_0.add(j) as i32);
                            sumi += v1
                                * (q8.qs[a_idx + 32] as i32)
                                * (*scales_1.add(j) as i32);
                        }
                        sumf[j] += sumi as f32 * fp16_to_fp32(q5.d[j]) * q8.d;
                    }
                }

                for sb in 0..8 {
                    let mins = utmp.as_ptr() as *const u8;
                    let mins = mins.add(8 + sb * 16);
                    for j in 0..NCOLS {
                        sum_minf[j] += (*mins.add(j) as f32)
                            * (q8.bsums[sb * 2] + q8.bsums[sb * 2 + 1]) as f32
                            * fp16_to_fp32(q5.dmin[j])
                            * q8.d;
                    }
                }
            }

            for j in 0..NCOLS {
                output[x * NCOLS + j] = sumf[j] - sum_minf[j];
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemv_q5_k_8x8_q8_k(
    _weight: &[BlockQ5_Kx8],
    _input: &[BlockQ8_K],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
) {
    unimplemented!("GEMV requires aarch64 with DOTPROD");
}

/// Q6_K 8x4 GEMV (blocklen=4)
#[cfg(target_arch = "aarch64")]
pub fn gemv_q6_k_8x4_q8_k(
    weight: &[BlockQ6_Kx8],
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
) {
    const BLOCKLEN: usize = 4;
    const NCOLS: usize = 8;

    assert!(out_features % NCOLS == 0);
    assert!(in_features % QK_K == 0);

    let nb = in_features / QK_K;
    let nc = out_features / NCOLS;

    unsafe {
        for x in 0..nc {
            let b_ptr = weight.as_ptr().add(x * nb);
            let mut sumf: [f32; 8] = [0.0; 8];

            for l in 0..nb {
                let q6 = &*b_ptr.add(l);
                let q8 = &input[l];

                for k in 0..(QK_K / (2 * BLOCKLEN)) {
                    let scale_idx = (k / 8) * 8 + (k % 4) + ((k / 4) % 2) * 4;

                    for j in 0..NCOLS {
                        let mut sumi: i32 = 0;
                        for i in 0..BLOCKLEN {
                            let ql_idx =
                                k * NCOLS * BLOCKLEN + j * BLOCKLEN + i;
                            let qh_idx = ql_idx / 4;
                            let qh_shift = (ql_idx % 4) * 2;

                            let ql = q6.ql[ql_idx];
                            let qh = q6.qh[qh_idx];

                            let v = ((ql & 0xF) as i32)
                                | ((((qh >> qh_shift) & 3) as i32) << 4);
                            let v = if v >= 32 { v - 64 } else { v };

                            let a_idx = (k / 8) * 64 + (k % 8) * BLOCKLEN + i;
                            sumi += v
                                * (q8.qs[a_idx] as i32)
                                * (q6.scales[scale_idx] as i32);
                        }
                        sumf[j] += sumi as f32 * fp16_to_fp32(q6.d[j]) * q8.d;
                    }
                }
            }

            for j in 0..NCOLS {
                output[x * NCOLS + j] = sumf[j];
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemv_q6_k_8x4_q8_k(
    _weight: &[BlockQ6_Kx8],
    _input: &[BlockQ8_K],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
) {
    unimplemented!("GEMV requires aarch64 with DOTPROD");
}

/// Q6_K 8x8 GEMV (blocklen=8)
#[cfg(target_arch = "aarch64")]
pub fn gemv_q6_k_8x8_q8_k(
    weight: &[BlockQ6_Kx8],
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
) {
    const BLOCKLEN: usize = 8;
    const NCOLS: usize = 8;

    assert!(out_features % NCOLS == 0);
    assert!(in_features % QK_K == 0);

    let nb = in_features / QK_K;
    let nc = out_features / NCOLS;

    unsafe {
        for x in 0..nc {
            let b_ptr = weight.as_ptr().add(x * nb);
            let mut sumf: [f32; 8] = [0.0; 8];

            for l in 0..nb {
                let q6 = &*b_ptr.add(l);
                let q8 = &input[l];

                for k in 0..(QK_K / (2 * BLOCKLEN)) {
                    let scale_idx = (k / 8) * 8 + (k % 4) + ((k / 4) % 2) * 4;

                    for j in 0..NCOLS {
                        let mut sumi: i32 = 0;
                        for i in 0..BLOCKLEN {
                            let ql_idx =
                                k * NCOLS * BLOCKLEN + j * BLOCKLEN + i;
                            let qh_idx = ql_idx / 4;
                            let qh_shift = (ql_idx % 4) * 2;

                            let ql = q6.ql[ql_idx];
                            let qh = q6.qh[qh_idx];

                            let v = ((ql & 0xF) as i32)
                                | ((((qh >> qh_shift) & 3) as i32) << 4);
                            let v = if v >= 32 { v - 64 } else { v };

                            let a_idx = (k >> 2) * 64 + (k % 4) * BLOCKLEN + i;
                            sumi += v
                                * (q8.qs[a_idx] as i32)
                                * (q6.scales[scale_idx] as i32);
                        }
                        sumf[j] += sumi as f32 * fp16_to_fp32(q6.d[j]) * q8.d;
                    }
                }
            }

            for j in 0..NCOLS {
                output[x * NCOLS + j] = sumf[j];
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemv_q6_k_8x8_q8_k(
    _weight: &[BlockQ6_Kx8],
    _input: &[BlockQ8_K],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
) {
    unimplemented!("GEMV requires aarch64 with DOTPROD");
}

// ============================================================================
// IQ4_NL 8x8 GEMV (blocklen=8, ncols=8)
// ============================================================================

/// IQ4_NL 8x8 GEMV (blocklen=8)
/// Uses standard Q8_0 input (not interleaved)
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemv_iq4_nl_8x8_q8_0(
    weight: &[BlockIQ4NLx8],
    input: &[BlockQ8_0],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
) {
    const QK: usize = 32;
    const BLOCKLEN: usize = 8;
    const NCOLS: usize = 8;

    assert!(out_features % NCOLS == 0);
    assert!(in_features % QK == 0);

    let nb = in_features / QK;
    let nc = out_features / NCOLS;

    // IQ4_NL lookup table
    const KVALUES: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89,
        113,
    ];

    let values = vld1q_s8(KVALUES.as_ptr());
    let m4b = vdupq_n_u8(0x0f);

    for x in 0..nc {
        let b_ptr = weight.as_ptr().add(x * nb);
        let mut sumf: [f32; 8] = [0.0; 8];

        for l in 0..nb {
            let iq4 = &*b_ptr.add(l);
            let q8 = &input[l];

            // Load scales
            let d_arr: [f32; 8] = [
                fp16_to_fp32(iq4.d[0]),
                fp16_to_fp32(iq4.d[1]),
                fp16_to_fp32(iq4.d[2]),
                fp16_to_fp32(iq4.d[3]),
                fp16_to_fp32(iq4.d[4]),
                fp16_to_fp32(iq4.d[5]),
                fp16_to_fp32(iq4.d[6]),
                fp16_to_fp32(iq4.d[7]),
            ];

            // Process 2 sub-blocks (k=0,1)
            for k in 0..(QK / (2 * BLOCKLEN)) {
                // Load Q8 input for this k
                let q8_base = k * BLOCKLEN;
                let q8_lo = vld1_s8(q8.qs.as_ptr().add(q8_base));
                let q8_hi = vld1_s8(q8.qs.as_ptr().add(q8_base + QK / 2));

                // Process each column
                for j in 0..NCOLS {
                    // Load 8 bytes of weight for this column
                    let w_ptr = iq4
                        .qs
                        .as_ptr()
                        .add(k * NCOLS * BLOCKLEN + j * BLOCKLEN);
                    let w_bytes = vld1_u8(w_ptr);

                    // Extract low and high nibbles
                    let idx_lo = vand_u8(w_bytes, vget_low_u8(m4b));
                    let idx_hi = vshr_n_u8(w_bytes, 4);

                    // Lookup values (vqtbl1_s8: int8x16_t table, uint8x8_t idx -> int8x8_t)
                    let v_lo = vqtbl1_s8(values, idx_lo);
                    let v_hi = vqtbl1_s8(values, idx_hi);

                    // Dot product
                    let sumi_lo = vdot_s32(vdup_n_s32(0), v_lo, q8_lo);
                    let sumi_hi = vdot_s32(vdup_n_s32(0), v_hi, q8_hi);

                    let sumi = vaddv_s32(vadd_s32(sumi_lo, sumi_hi));
                    sumf[j] += sumi as f32 * d_arr[j] * fp16_to_fp32(q8.d);
                }
            }
        }

        for j in 0..NCOLS {
            output[x * NCOLS + j] = sumf[j];
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemv_iq4_nl_8x8_q8_0(
    _weight: &[BlockIQ4NLx8],
    _input: &[BlockQ8_0],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
) {
    unimplemented!("GEMV requires aarch64 with DOTPROD");
}

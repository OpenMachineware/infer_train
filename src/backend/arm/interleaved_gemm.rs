// Interleaved GEMM kernels for Q4_K, Q5_K, and Q6_K quantization formats
// Uses 8-column interleaved weights and 4-row interleaved inputs

#[cfg(target_arch = "aarch64")]
use crate::types::fp16_to_fp32;
use crate::types::{
    BlockQ4_K, BlockQ4_Kx8, BlockQ5_K, BlockQ5_Kx8, BlockQ6_K, BlockQ6_Kx8,
    BlockQ8_K, BlockQ8_Kx4, QK_K,
};

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

/// Decode BlockQ5_Kx8 scales and mins (follows llama.cpp's decode_q_Kx8_6bit_scales)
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

#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct WorkParams {
    weight_ptr: *const BlockQ5_Kx8,
    input_ptr: *const BlockQ8_Kx4,
    output_ptr: *mut f32,
    nb: usize,
    out_features: usize,
    n_tokens: usize,
}

#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct WorkParamsQ4K {
    weight_ptr: *const BlockQ4_Kx8,
    input_ptr: *const BlockQ8_Kx4,
    output_ptr: *mut f32,
    nb: usize,
    out_features: usize,
    n_tokens: usize,
}

#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct WorkParamsQ6K {
    weight_ptr: *const BlockQ6_Kx8,
    input_ptr: *const BlockQ8_Kx4,
    output_ptr: *mut f32,
    nb: usize,
    out_features: usize,
    n_tokens: usize,
}

/// Q5_K work function - follows llama.cpp's ggml_gemv_q5_K_8x4_q8_K
#[cfg(target_arch = "aarch64")]
unsafe fn gemm_work_fn(task_idx: usize, _tid: usize, data: *const u8) {
    let params = &*(data as *const WorkParams);

    let n_token_groups = params.n_tokens / 4;
    let row_group = task_idx / n_token_groups;
    let token_group = task_idx % n_token_groups;

    let weight_ptr = params.weight_ptr.add(row_group * params.nb);
    let input_ptr = params.input_ptr.add(token_group * params.nb);

    let row_start = token_group * 4;
    let col_start = row_group * 8;

    let m4b = vdupq_n_u8(0x0f);
    let mone = vdupq_n_u8(1);
    let mtwo = vdupq_n_u8(2);

    const COL_GROUPS: usize = 2;
    const Q8_K_BLOCKLEN: usize = 4;
    const ACC_SIZE: usize = Q8_K_BLOCKLEN * COL_GROUPS;

    let mut acc_f32 = [vdupq_n_f32(0.0f32); ACC_SIZE];

    for b in 0..params.nb {
        let q5 = &*weight_ptr.add(b);
        let q8 = &*input_ptr.add(b);

        let d_vals: [f32; 8] = [
            fp16_to_fp32(q5.d[0]),
            fp16_to_fp32(q5.d[1]),
            fp16_to_fp32(q5.d[2]),
            fp16_to_fp32(q5.d[3]),
            fp16_to_fp32(q5.d[4]),
            fp16_to_fp32(q5.d[5]),
            fp16_to_fp32(q5.d[6]),
            fp16_to_fp32(q5.d[7]),
        ];
        let dmin_vals: [f32; 8] = [
            fp16_to_fp32(q5.dmin[0]),
            fp16_to_fp32(q5.dmin[1]),
            fp16_to_fp32(q5.dmin[2]),
            fp16_to_fp32(q5.dmin[3]),
            fp16_to_fp32(q5.dmin[4]),
            fp16_to_fp32(q5.dmin[5]),
            fp16_to_fp32(q5.dmin[6]),
            fp16_to_fp32(q5.dmin[7]),
        ];

        let q8_d = vld1q_f32(q8.d.as_ptr());

        let mut sbd_scale_0123: [float32x4_t; Q8_K_BLOCKLEN] =
            [vdupq_n_f32(0.0); Q8_K_BLOCKLEN];
        let mut sbd_scale_4567: [float32x4_t; Q8_K_BLOCKLEN] =
            [vdupq_n_f32(0.0); Q8_K_BLOCKLEN];
        let mut sbd_min_0123: [float32x4_t; Q8_K_BLOCKLEN] =
            [vdupq_n_f32(0.0); Q8_K_BLOCKLEN];
        let mut sbd_min_4567: [float32x4_t; Q8_K_BLOCKLEN] =
            [vdupq_n_f32(0.0); Q8_K_BLOCKLEN];

        let q5_d_0123 = vld1q_f32(d_vals.as_ptr());
        let q5_d_4567 = vld1q_f32(d_vals.as_ptr().add(4));
        let q5_dmin_0123 = vld1q_f32(dmin_vals.as_ptr());
        let q5_dmin_4567 = vld1q_f32(dmin_vals.as_ptr().add(4));

        sbd_scale_0123[0] = vmulq_laneq_f32(q5_d_0123, q8_d, 0);
        sbd_scale_4567[0] = vmulq_laneq_f32(q5_d_4567, q8_d, 0);
        sbd_min_0123[0] = vmulq_laneq_f32(q5_dmin_0123, q8_d, 0);
        sbd_min_4567[0] = vmulq_laneq_f32(q5_dmin_4567, q8_d, 0);

        sbd_scale_0123[1] = vmulq_laneq_f32(q5_d_0123, q8_d, 1);
        sbd_scale_4567[1] = vmulq_laneq_f32(q5_d_4567, q8_d, 1);
        sbd_min_0123[1] = vmulq_laneq_f32(q5_dmin_0123, q8_d, 1);
        sbd_min_4567[1] = vmulq_laneq_f32(q5_dmin_4567, q8_d, 1);

        sbd_scale_0123[2] = vmulq_laneq_f32(q5_d_0123, q8_d, 2);
        sbd_scale_4567[2] = vmulq_laneq_f32(q5_d_4567, q8_d, 2);
        sbd_min_0123[2] = vmulq_laneq_f32(q5_dmin_0123, q8_d, 2);
        sbd_min_4567[2] = vmulq_laneq_f32(q5_dmin_4567, q8_d, 2);

        sbd_scale_0123[3] = vmulq_laneq_f32(q5_d_0123, q8_d, 3);
        sbd_scale_4567[3] = vmulq_laneq_f32(q5_d_4567, q8_d, 3);
        sbd_min_0123[3] = vmulq_laneq_f32(q5_dmin_0123, q8_d, 3);
        sbd_min_4567[3] = vmulq_laneq_f32(q5_dmin_4567, q8_d, 3);

        let bsums: [int16x8_t; Q8_K_BLOCKLEN] = [
            vpaddq_s16(
                vld1q_s16(q8.bsums.as_ptr().add(0)),
                vld1q_s16(q8.bsums.as_ptr().add(8)),
            ),
            vpaddq_s16(
                vld1q_s16(q8.bsums.as_ptr().add(16)),
                vld1q_s16(q8.bsums.as_ptr().add(24)),
            ),
            vpaddq_s16(
                vld1q_s16(q8.bsums.as_ptr().add(32)),
                vld1q_s16(q8.bsums.as_ptr().add(40)),
            ),
            vpaddq_s16(
                vld1q_s16(q8.bsums.as_ptr().add(48)),
                vld1q_s16(q8.bsums.as_ptr().add(56)),
            ),
        ];
        let mut bsums_arr: [[i16; 8]; Q8_K_BLOCKLEN] = [[0; 8]; Q8_K_BLOCKLEN];
        for row in 0..Q8_K_BLOCKLEN {
            vst1q_s16(bsums_arr[row].as_mut_ptr(), bsums[row]);
        }

        let mut bias_acc: [int32x4_t; ACC_SIZE] = [vdupq_n_s32(0); ACC_SIZE];

        let qh_base = q5.qh.as_ptr();
        let mut qh: [[uint8x16_t; 8]; COL_GROUPS] =
            [[vdupq_n_u8(0); 8]; COL_GROUPS];
        for c in 0..COL_GROUPS {
            for i in 0..8 {
                qh[c][i] = vld1q_u8(qh_base.add(i * 32 + 16 * c));
            }
        }

        for sb in 0..4 {
            let mut acc_lo: [int32x4_t; ACC_SIZE] = [vdupq_n_s32(0); ACC_SIZE];
            let mut acc_hi: [int32x4_t; ACC_SIZE] = [vdupq_n_s32(0); ACC_SIZE];

            let mut q5sb_mins: [int16x8_t; 2] = [vdupq_n_s16(0); 2];
            let mut q5sb_scales: [[i8; 8]; 2] = [[0; 8]; 2];

            decode_scales_mins(
                q5.scales.as_ptr().add(sb * 24),
                &mut q5sb_mins[0],
                &mut q5sb_scales[0],
            );
            decode_scales_mins(
                q5.scales.as_ptr().add(sb * 24 + 12),
                &mut q5sb_mins[1],
                &mut q5sb_scales[1],
            );

            let q5sb_scales_0 = vmovl_s8(vld1_s8(&q5sb_scales[0][0]));
            let q5sb_scales_1 = vmovl_s8(vld1_s8(&q5sb_scales[1][0]));

            for k in 0..8 {
                let q8_blk0 = vld1q_s8(q8.qs.as_ptr().add(sb * 256 + 16 * k));
                let q8_blk1 =
                    vld1q_s8(q8.qs.as_ptr().add(sb * 256 + 16 * k + 128));

                let q5_0123 = vld1q_u8(q5.qs.as_ptr().add(sb * QK_K + 32 * k));
                let q5_4567 =
                    vld1q_u8(q5.qs.as_ptr().add(sb * QK_K + 32 * k + 16));

                let hbit_lo_0123 = vandq_u8(qh[0][k], mone);
                let hbit_hi_0123 = vshlq_n_u8(vandq_u8(qh[0][k], mtwo), 3);
                qh[0][k] = vshrq_n_u8(qh[0][k], 2);

                let hbit_lo_4567 = vandq_u8(qh[1][k], mone);
                let hbit_hi_4567 = vshlq_n_u8(vandq_u8(qh[1][k], mtwo), 3);
                qh[1][k] = vshrq_n_u8(qh[1][k], 2);

                let q5_0123_lo = vreinterpretq_s8_u8(vsliq_n_u8(
                    vandq_u8(q5_0123, m4b),
                    hbit_lo_0123,
                    4,
                ));
                let q5_0123_hi = vreinterpretq_s8_u8(vorrq_u8(
                    vshrq_n_u8(q5_0123, 4),
                    hbit_hi_0123,
                ));

                let q5_4567_lo = vreinterpretq_s8_u8(vsliq_n_u8(
                    vandq_u8(q5_4567, m4b),
                    hbit_lo_4567,
                    4,
                ));
                let q5_4567_hi = vreinterpretq_s8_u8(vorrq_u8(
                    vshrq_n_u8(q5_4567, 4),
                    hbit_hi_4567,
                ));

                acc_lo[0] = vdotq_laneq_s32(acc_lo[0], q5_0123_lo, q8_blk0, 0);
                acc_hi[0] = vdotq_laneq_s32(acc_hi[0], q5_0123_hi, q8_blk1, 0);
                acc_lo[1] = vdotq_laneq_s32(acc_lo[1], q5_4567_lo, q8_blk0, 0);
                acc_hi[1] = vdotq_laneq_s32(acc_hi[1], q5_4567_hi, q8_blk1, 0);

                acc_lo[2] = vdotq_laneq_s32(acc_lo[2], q5_0123_lo, q8_blk0, 1);
                acc_hi[2] = vdotq_laneq_s32(acc_hi[2], q5_0123_hi, q8_blk1, 1);
                acc_lo[3] = vdotq_laneq_s32(acc_lo[3], q5_4567_lo, q8_blk0, 1);
                acc_hi[3] = vdotq_laneq_s32(acc_hi[3], q5_4567_hi, q8_blk1, 1);

                acc_lo[4] = vdotq_laneq_s32(acc_lo[4], q5_0123_lo, q8_blk0, 2);
                acc_hi[4] = vdotq_laneq_s32(acc_hi[4], q5_0123_hi, q8_blk1, 2);
                acc_lo[5] = vdotq_laneq_s32(acc_lo[5], q5_4567_lo, q8_blk0, 2);
                acc_hi[5] = vdotq_laneq_s32(acc_hi[5], q5_4567_hi, q8_blk1, 2);

                acc_lo[6] = vdotq_laneq_s32(acc_lo[6], q5_0123_lo, q8_blk0, 3);
                acc_hi[6] = vdotq_laneq_s32(acc_hi[6], q5_0123_hi, q8_blk1, 3);
                acc_lo[7] = vdotq_laneq_s32(acc_lo[7], q5_4567_lo, q8_blk0, 3);
                acc_hi[7] = vdotq_laneq_s32(acc_hi[7], q5_4567_hi, q8_blk1, 3);
            }

            let sc_0123_lo = vget_low_s16(q5sb_scales_0);
            let sc_4567_lo = vget_high_s16(q5sb_scales_0);
            let sc_0123_hi = vget_low_s16(q5sb_scales_1);
            let sc_4567_hi = vget_high_s16(q5sb_scales_1);

            for row in 0..Q8_K_BLOCKLEN {
                let bsums_vec_lo = vdup_n_s16(bsums_arr[row][2 * sb]);
                let bsums_vec_hi = vdup_n_s16(bsums_arr[row][2 * sb + 1]);

                bias_acc[2 * row] = vmlal_s16(
                    bias_acc[2 * row],
                    bsums_vec_lo,
                    vget_low_s16(q5sb_mins[0]),
                );
                bias_acc[2 * row] = vmlal_s16(
                    bias_acc[2 * row],
                    bsums_vec_hi,
                    vget_low_s16(q5sb_mins[1]),
                );
                bias_acc[2 * row + 1] = vmlal_s16(
                    bias_acc[2 * row + 1],
                    bsums_vec_lo,
                    vget_high_s16(q5sb_mins[0]),
                );
                bias_acc[2 * row + 1] = vmlal_s16(
                    bias_acc[2 * row + 1],
                    bsums_vec_hi,
                    vget_high_s16(q5sb_mins[1]),
                );

                let sumf_0123 = vcvtq_f32_s32(vaddq_s32(
                    vmulq_s32(vmovl_s16(sc_0123_lo), acc_lo[2 * row]),
                    vmulq_s32(vmovl_s16(sc_0123_hi), acc_hi[2 * row]),
                ));
                acc_f32[2 * row] =
                    vfmaq_f32(acc_f32[2 * row], sbd_scale_0123[row], sumf_0123);

                let sumf_4567 = vcvtq_f32_s32(vaddq_s32(
                    vmulq_s32(vmovl_s16(sc_4567_lo), acc_lo[2 * row + 1]),
                    vmulq_s32(vmovl_s16(sc_4567_hi), acc_hi[2 * row + 1]),
                ));
                acc_f32[2 * row + 1] = vfmaq_f32(
                    acc_f32[2 * row + 1],
                    sbd_scale_4567[row],
                    sumf_4567,
                );
            }
        }

        for row in 0..Q8_K_BLOCKLEN {
            acc_f32[2 * row] = vmlsq_f32(
                acc_f32[2 * row],
                vcvtq_f32_s32(bias_acc[2 * row]),
                sbd_min_0123[row],
            );
            acc_f32[2 * row + 1] = vmlsq_f32(
                acc_f32[2 * row + 1],
                vcvtq_f32_s32(bias_acc[2 * row + 1]),
                sbd_min_4567[row],
            );
        }
    }

    for row in 0..Q8_K_BLOCKLEN {
        let out_row = row_start + row;
        let out_col = col_start;
        let offset = out_row * params.out_features + out_col;

        vst1q_f32(params.output_ptr.add(offset), acc_f32[2 * row]);
        vst1q_f32(params.output_ptr.add(offset + 4), acc_f32[2 * row + 1]);
    }
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn gemm_q5_k_x8_q8_k_x4(
    weight: &[BlockQ5_Kx8],
    input: &[BlockQ8_Kx4],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_tokens: usize,
    n_threads: usize,
) {
    assert!(out_features % 8 == 0, "out_features must be multiple of 8");
    assert!(in_features % QK_K == 0, "in_features must be multiple of QK_K");
    assert!(n_tokens % 4 == 0, "n_tokens must be multiple of 4");

    let nb = in_features / QK_K;
    let n_row_groups = out_features / 8;
    let n_token_groups = n_tokens / 4;

    let params = WorkParams {
        weight_ptr: weight.as_ptr(),
        input_ptr: input.as_ptr(),
        output_ptr: output.as_mut_ptr(),
        nb,
        out_features,
        n_tokens,
    };

    crate::backend::thread_pool::parallel_stealing_raw(
        n_row_groups * n_token_groups,
        n_threads,
        gemm_work_fn,
        &params as *const _ as *const u8,
    );
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemm_q5_k_x8_q8_k_x4(
    _weight: &[BlockQ5_Kx8],
    _input: &[BlockQ8_Kx4],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
    _n_tokens: usize,
    _n_threads: usize,
) {
    unimplemented!("Interleaved GEMM requires aarch64 with DOTPROD");
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn gemm_q5_k_x8_dotprod(
    weight: &[BlockQ5_Kx8],
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_tokens: usize,
    n_threads: usize,
) {
    let input_interleaved = crate::backend::arm::repack::repack_input_q8_k(
        input,
        n_tokens,
        in_features,
    );
    gemm_q5_k_x8_q8_k_x4(
        weight,
        &input_interleaved,
        output,
        out_features,
        in_features,
        n_tokens,
        n_threads,
    );
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemm_q5_k_x8_dotprod(
    _weight: &[BlockQ5_Kx8],
    _input: &[BlockQ8_K],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
    _n_tokens: usize,
    _n_threads: usize,
) {
    unimplemented!("Interleaved GEMM requires aarch64 with DOTPROD");
}

// ============================================================================
// Q4_K Interleaved GEMM - follows llama.cpp's ggml_gemv_q4_K_8x4_q8_K
// ============================================================================

#[cfg(target_arch = "aarch64")]
unsafe fn gemm_q4_k_work_fn(task_idx: usize, _tid: usize, data: *const u8) {
    let params = &*(data as *const WorkParamsQ4K);

    let n_token_groups = params.n_tokens / 4;
    let row_group = task_idx / n_token_groups;
    let token_group = task_idx % n_token_groups;

    let weight_ptr = params.weight_ptr.add(row_group * params.nb);
    let input_ptr = params.input_ptr.add(token_group * params.nb);

    let row_start = token_group * 4;
    let col_start = row_group * 8;

    let m4b = vdupq_n_u8(0x0f);

    const Q8_K_BLOCKLEN: usize = 4;
    const ACC_SIZE: usize = Q8_K_BLOCKLEN * 2; // 8 outputs per row_group

    let mut acc_f32 = [vdupq_n_f32(0.0f32); ACC_SIZE];

    for b in 0..params.nb {
        let q4 = &*weight_ptr.add(b);
        let q8 = &*input_ptr.add(b);

        let d_vals: [f32; 8] = [
            fp16_to_fp32(q4.d[0]),
            fp16_to_fp32(q4.d[1]),
            fp16_to_fp32(q4.d[2]),
            fp16_to_fp32(q4.d[3]),
            fp16_to_fp32(q4.d[4]),
            fp16_to_fp32(q4.d[5]),
            fp16_to_fp32(q4.d[6]),
            fp16_to_fp32(q4.d[7]),
        ];
        let dmin_vals: [f32; 8] = [
            fp16_to_fp32(q4.dmin[0]),
            fp16_to_fp32(q4.dmin[1]),
            fp16_to_fp32(q4.dmin[2]),
            fp16_to_fp32(q4.dmin[3]),
            fp16_to_fp32(q4.dmin[4]),
            fp16_to_fp32(q4.dmin[5]),
            fp16_to_fp32(q4.dmin[6]),
            fp16_to_fp32(q4.dmin[7]),
        ];

        let q8_d = vld1q_f32(q8.d.as_ptr());

        let mut sbd_scale_0123: [float32x4_t; Q8_K_BLOCKLEN] =
            [vdupq_n_f32(0.0); Q8_K_BLOCKLEN];
        let mut sbd_scale_4567: [float32x4_t; Q8_K_BLOCKLEN] =
            [vdupq_n_f32(0.0); Q8_K_BLOCKLEN];
        let mut sbd_min_0123: [float32x4_t; Q8_K_BLOCKLEN] =
            [vdupq_n_f32(0.0); Q8_K_BLOCKLEN];
        let mut sbd_min_4567: [float32x4_t; Q8_K_BLOCKLEN] =
            [vdupq_n_f32(0.0); Q8_K_BLOCKLEN];

        let q4_d_0123 = vld1q_f32(d_vals.as_ptr());
        let q4_d_4567 = vld1q_f32(d_vals.as_ptr().add(4));
        let q4_dmin_0123 = vld1q_f32(dmin_vals.as_ptr());
        let q4_dmin_4567 = vld1q_f32(dmin_vals.as_ptr().add(4));

        sbd_scale_0123[0] = vmulq_laneq_f32(q4_d_0123, q8_d, 0);
        sbd_scale_4567[0] = vmulq_laneq_f32(q4_d_4567, q8_d, 0);
        sbd_min_0123[0] = vmulq_laneq_f32(q4_dmin_0123, q8_d, 0);
        sbd_min_4567[0] = vmulq_laneq_f32(q4_dmin_4567, q8_d, 0);

        sbd_scale_0123[1] = vmulq_laneq_f32(q4_d_0123, q8_d, 1);
        sbd_scale_4567[1] = vmulq_laneq_f32(q4_d_4567, q8_d, 1);
        sbd_min_0123[1] = vmulq_laneq_f32(q4_dmin_0123, q8_d, 1);
        sbd_min_4567[1] = vmulq_laneq_f32(q4_dmin_4567, q8_d, 1);

        sbd_scale_0123[2] = vmulq_laneq_f32(q4_d_0123, q8_d, 2);
        sbd_scale_4567[2] = vmulq_laneq_f32(q4_d_4567, q8_d, 2);
        sbd_min_0123[2] = vmulq_laneq_f32(q4_dmin_0123, q8_d, 2);
        sbd_min_4567[2] = vmulq_laneq_f32(q4_dmin_4567, q8_d, 2);

        sbd_scale_0123[3] = vmulq_laneq_f32(q4_d_0123, q8_d, 3);
        sbd_scale_4567[3] = vmulq_laneq_f32(q4_d_4567, q8_d, 3);
        sbd_min_0123[3] = vmulq_laneq_f32(q4_dmin_0123, q8_d, 3);
        sbd_min_4567[3] = vmulq_laneq_f32(q4_dmin_4567, q8_d, 3);

        // Load and process bsums for min correction
        let bsums: [int16x8_t; Q8_K_BLOCKLEN] = [
            vpaddq_s16(
                vld1q_s16(q8.bsums.as_ptr().add(0)),
                vld1q_s16(q8.bsums.as_ptr().add(8)),
            ),
            vpaddq_s16(
                vld1q_s16(q8.bsums.as_ptr().add(16)),
                vld1q_s16(q8.bsums.as_ptr().add(24)),
            ),
            vpaddq_s16(
                vld1q_s16(q8.bsums.as_ptr().add(32)),
                vld1q_s16(q8.bsums.as_ptr().add(40)),
            ),
            vpaddq_s16(
                vld1q_s16(q8.bsums.as_ptr().add(48)),
                vld1q_s16(q8.bsums.as_ptr().add(56)),
            ),
        ];
        let mut bsums_arr: [[i16; 8]; Q8_K_BLOCKLEN] = [[0; 8]; Q8_K_BLOCKLEN];
        for row in 0..Q8_K_BLOCKLEN {
            vst1q_s16(bsums_arr[row].as_mut_ptr(), bsums[row]);
        }

        let mut bias_acc: [int32x4_t; ACC_SIZE] = [vdupq_n_s32(0); ACC_SIZE];

        // Process each sub-block (Q4_K has 4 sub-blocks of 64 elements each)
        // Each sub-block uses 2 scales (one for low nibbles, one for high nibbles)
        for sb in 0..4 {
            let mut acc_lo: [int32x4_t; ACC_SIZE] = [vdupq_n_s32(0); ACC_SIZE];
            let mut acc_hi: [int32x4_t; ACC_SIZE] = [vdupq_n_s32(0); ACC_SIZE];

            let mut q4sb_mins: [int16x8_t; 2] = [vdupq_n_s16(0); 2];
            let mut q4sb_scales: [[i8; 8]; 2] = [[0; 8]; 2];

            decode_scales_mins(
                q4.scales.as_ptr().add(sb * 24),
                &mut q4sb_mins[0],
                &mut q4sb_scales[0],
            );
            decode_scales_mins(
                q4.scales.as_ptr().add(sb * 24 + 12),
                &mut q4sb_mins[1],
                &mut q4sb_scales[1],
            );

            let q4sb_scales_0 = vmovl_s8(vld1_s8(&q4sb_scales[0][0]));
            let q4sb_scales_1 = vmovl_s8(vld1_s8(&q4sb_scales[1][0]));

            // Process 64 elements per sub-block
            // BlockQ4_Kx8 layout (interleaved):
            // - Bytes 0-255: block bytes 0-31 from each of 8 blocks (sb=0)
            // - Bytes 256-511: block bytes 32-63 from each block (sb=1)
            // - Bytes 512-767: block bytes 64-95 from each block (sb=2)
            // - Bytes 768-1023: block bytes 96-127 from each block (sb=3)
            //
            // Q8_Kx4 layout: interleaved by element
            // qs[j] = input[j % 4].qs[j / 4]
            // For sub-block sb, each token has 64 Q8 values at positions [sb*64, sb*64+63]
            // In interleaved format: positions [sb*256, sb*256+255]

            for k in 0..8 {
                // Load Q8 vectors - each 16-byte load gets 4 bytes from each of 4 tokens
                // Position in interleaved format: sb*256 + k*16 for 16 bytes
                // This gives elements [k*4, k*4+3] from each of 4 tokens
                let q8_blk0 = vld1q_s8(q8.qs.as_ptr().add(sb * 256 + 16 * k));
                let q8_blk1 =
                    vld1q_s8(q8.qs.as_ptr().add(sb * 256 + 16 * k + 128));

                // Load Q4 data for 8 columns (interleaved)
                // Same pattern as Q5_K: sb*256 + 32*k gives blocks 0-3 data
                // sb*256 + 32*k + 16 gives blocks 4-7 data
                let q4_0123 = vld1q_u8(q4.qs.as_ptr().add(sb * QK_K + 32 * k));
                let q4_4567 =
                    vld1q_u8(q4.qs.as_ptr().add(sb * QK_K + 32 * k + 16));

                // Q4_K has no high bits (qh), so just use low and high nibbles
                let q4_0123_lo = vreinterpretq_s8_u8(vandq_u8(q4_0123, m4b));
                let q4_0123_hi = vreinterpretq_s8_u8(vshrq_n_u8(q4_0123, 4));
                let q4_4567_lo = vreinterpretq_s8_u8(vandq_u8(q4_4567, m4b));
                let q4_4567_hi = vreinterpretq_s8_u8(vshrq_n_u8(q4_4567, 4));

                // Accumulate for each token (4 tokens) and column group (2 groups)
                // Index: 2 * row + col_group
                // Token 0, columns 0-3
                acc_lo[0] = vdotq_laneq_s32(acc_lo[0], q4_0123_lo, q8_blk0, 0);
                acc_hi[0] = vdotq_laneq_s32(acc_hi[0], q4_0123_hi, q8_blk1, 0);
                // Token 0, columns 4-7
                acc_lo[1] = vdotq_laneq_s32(acc_lo[1], q4_4567_lo, q8_blk0, 0);
                acc_hi[1] = vdotq_laneq_s32(acc_hi[1], q4_4567_hi, q8_blk1, 0);

                // Token 1, columns 0-3
                acc_lo[2] = vdotq_laneq_s32(acc_lo[2], q4_0123_lo, q8_blk0, 1);
                acc_hi[2] = vdotq_laneq_s32(acc_hi[2], q4_0123_hi, q8_blk1, 1);
                // Token 1, columns 4-7
                acc_lo[3] = vdotq_laneq_s32(acc_lo[3], q4_4567_lo, q8_blk0, 1);
                acc_hi[3] = vdotq_laneq_s32(acc_hi[3], q4_4567_hi, q8_blk1, 1);

                // Token 2, columns 0-3
                acc_lo[4] = vdotq_laneq_s32(acc_lo[4], q4_0123_lo, q8_blk0, 2);
                acc_hi[4] = vdotq_laneq_s32(acc_hi[4], q4_0123_hi, q8_blk1, 2);
                // Token 2, columns 4-7
                acc_lo[5] = vdotq_laneq_s32(acc_lo[5], q4_4567_lo, q8_blk0, 2);
                acc_hi[5] = vdotq_laneq_s32(acc_hi[5], q4_4567_hi, q8_blk1, 2);

                // Token 3, columns 0-3
                acc_lo[6] = vdotq_laneq_s32(acc_lo[6], q4_0123_lo, q8_blk0, 3);
                acc_hi[6] = vdotq_laneq_s32(acc_hi[6], q4_0123_hi, q8_blk1, 3);
                // Token 3, columns 4-7
                acc_lo[7] = vdotq_laneq_s32(acc_lo[7], q4_4567_lo, q8_blk0, 3);
                acc_hi[7] = vdotq_laneq_s32(acc_hi[7], q4_4567_hi, q8_blk1, 3);
            }

            // Apply scales and accumulate
            let sc_0123_lo = vget_low_s16(q4sb_scales_0);
            let sc_4567_lo = vget_high_s16(q4sb_scales_0);
            let sc_0123_hi = vget_low_s16(q4sb_scales_1);
            let sc_4567_hi = vget_high_s16(q4sb_scales_1);

            for row in 0..Q8_K_BLOCKLEN {
                let bsums_vec_lo = vdup_n_s16(bsums_arr[row][2 * sb]);
                let bsums_vec_hi = vdup_n_s16(bsums_arr[row][2 * sb + 1]);

                bias_acc[2 * row] = vmlal_s16(
                    bias_acc[2 * row],
                    bsums_vec_lo,
                    vget_low_s16(q4sb_mins[0]),
                );
                bias_acc[2 * row] = vmlal_s16(
                    bias_acc[2 * row],
                    bsums_vec_hi,
                    vget_low_s16(q4sb_mins[1]),
                );
                bias_acc[2 * row + 1] = vmlal_s16(
                    bias_acc[2 * row + 1],
                    bsums_vec_lo,
                    vget_high_s16(q4sb_mins[0]),
                );
                bias_acc[2 * row + 1] = vmlal_s16(
                    bias_acc[2 * row + 1],
                    bsums_vec_hi,
                    vget_high_s16(q4sb_mins[1]),
                );

                let sumf_0123 = vcvtq_f32_s32(vaddq_s32(
                    vmulq_s32(vmovl_s16(sc_0123_lo), acc_lo[2 * row]),
                    vmulq_s32(vmovl_s16(sc_0123_hi), acc_hi[2 * row]),
                ));
                acc_f32[2 * row] =
                    vfmaq_f32(acc_f32[2 * row], sbd_scale_0123[row], sumf_0123);

                let sumf_4567 = vcvtq_f32_s32(vaddq_s32(
                    vmulq_s32(vmovl_s16(sc_4567_lo), acc_lo[2 * row + 1]),
                    vmulq_s32(vmovl_s16(sc_4567_hi), acc_hi[2 * row + 1]),
                ));
                acc_f32[2 * row + 1] = vfmaq_f32(
                    acc_f32[2 * row + 1],
                    sbd_scale_4567[row],
                    sumf_4567,
                );
            }
        }

        // Apply min correction
        for row in 0..Q8_K_BLOCKLEN {
            acc_f32[2 * row] = vmlsq_f32(
                acc_f32[2 * row],
                vcvtq_f32_s32(bias_acc[2 * row]),
                sbd_min_0123[row],
            );
            acc_f32[2 * row + 1] = vmlsq_f32(
                acc_f32[2 * row + 1],
                vcvtq_f32_s32(bias_acc[2 * row + 1]),
                sbd_min_4567[row],
            );
        }
    }

    // Store results
    for row in 0..Q8_K_BLOCKLEN {
        let out_row = row_start + row;
        let out_col = col_start;
        let offset = out_row * params.out_features + out_col;

        vst1q_f32(params.output_ptr.add(offset), acc_f32[2 * row]);
        vst1q_f32(params.output_ptr.add(offset + 4), acc_f32[2 * row + 1]);
    }
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn gemm_q4_k_x8_q8_k_x4(
    weight: &[BlockQ4_Kx8],
    input: &[BlockQ8_Kx4],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_tokens: usize,
    n_threads: usize,
) {
    assert!(out_features % 8 == 0);
    assert!(in_features % QK_K == 0);
    assert!(n_tokens % 4 == 0);

    let nb = in_features / QK_K;
    let n_row_groups = out_features / 8;
    let n_token_groups = n_tokens / 4;

    let params = WorkParamsQ4K {
        weight_ptr: weight.as_ptr(),
        input_ptr: input.as_ptr(),
        output_ptr: output.as_mut_ptr(),
        nb,
        out_features,
        n_tokens,
    };

    crate::backend::thread_pool::parallel_stealing_raw(
        n_row_groups * n_token_groups,
        n_threads,
        gemm_q4_k_work_fn,
        &params as *const _ as *const u8,
    );
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemm_q4_k_x8_q8_k_x4(
    _weight: &[BlockQ4_Kx8],
    _input: &[BlockQ8_Kx4],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
    _n_tokens: usize,
    _n_threads: usize,
) {
    unimplemented!("Interleaved GEMM requires aarch64 with DOTPROD");
}

// ============================================================================
// Q6_K Interleaved GEMM
// ============================================================================

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn gemm_q6_k_work_fn(task_idx: usize, _tid: usize, data: *const u8) {
    let params = &*(data as *const WorkParamsQ6K);

    let n_token_groups = params.n_tokens / 4;
    let row_group = task_idx / n_token_groups;
    let token_group = task_idx % n_token_groups;

    let weight_ptr = params.weight_ptr.add(row_group * params.nb);
    let input_ptr = params.input_ptr.add(token_group * params.nb);

    let row_start = token_group * 4;
    let col_start = row_group * 8;

    // Based on llama.cpp's ggml_gemm_q6_K_8x4_q8_K
    const NCOLS_INTERLEAVED: usize = 8;
    const Q8_K_BLOCKLEN: usize = 4;
    const COL_GROUPS: usize = NCOLS_INTERLEAVED / 4;
    const ACC_SIZE: usize = Q8_K_BLOCKLEN * COL_GROUPS;

    let m4b = vdupq_n_u8(0x0f);
    let mask_lo = vdupq_n_u8(0x03);
    let mask_hi = vdupq_n_u8(0x30);
    let m32s = vdupq_n_s8(32);

    let mut acc_f32: [float32x4_t; ACC_SIZE] = std::mem::zeroed();

    for b in 0..params.nb {
        let q6 = &*weight_ptr.add(b);
        let q8 = &*input_ptr.add(b);

        // Load block scales (fp16 to fp32)
        let d_arr_0123: [f32; 4] = [
            fp16_to_fp32(q6.d[0]),
            fp16_to_fp32(q6.d[1]),
            fp16_to_fp32(q6.d[2]),
            fp16_to_fp32(q6.d[3]),
        ];
        let d_arr_4567: [f32; 4] = [
            fp16_to_fp32(q6.d[4]),
            fp16_to_fp32(q6.d[5]),
            fp16_to_fp32(q6.d[6]),
            fp16_to_fp32(q6.d[7]),
        ];
        let q6_d_0123 = vld1q_f32(d_arr_0123.as_ptr());
        let q6_d_4567 = vld1q_f32(d_arr_4567.as_ptr());
        let q8_d_0123 = vld1q_f32(q8.d.as_ptr());

        let mut sbd_scale_0123: [float32x4_t; 4] = std::mem::zeroed();
        let mut sbd_scale_4567: [float32x4_t; 4] = std::mem::zeroed();

        sbd_scale_0123[0] = vmulq_laneq_f32(q6_d_0123, q8_d_0123, 0);
        sbd_scale_4567[0] = vmulq_laneq_f32(q6_d_4567, q8_d_0123, 0);
        sbd_scale_0123[1] = vmulq_laneq_f32(q6_d_0123, q8_d_0123, 1);
        sbd_scale_4567[1] = vmulq_laneq_f32(q6_d_4567, q8_d_0123, 1);
        sbd_scale_0123[2] = vmulq_laneq_f32(q6_d_0123, q8_d_0123, 2);
        sbd_scale_4567[2] = vmulq_laneq_f32(q6_d_4567, q8_d_0123, 2);
        sbd_scale_0123[3] = vmulq_laneq_f32(q6_d_0123, q8_d_0123, 3);
        sbd_scale_4567[3] = vmulq_laneq_f32(q6_d_4567, q8_d_0123, 3);

        let mut acc_s32: [int32x4_t; ACC_SIZE] = std::mem::zeroed();

        // Load all 16 scales
        let mut q6_scales: [i16; 128] = [0; 128];
        for i in 0..16 {
            let scales = vmovl_s8(vld1_s8(q6.scales.as_ptr().add(i * 8)));
            vst1q_s16(q6_scales.as_mut_ptr().add(i * 8), scales);
        }

        for half in 0..2 {
            let ql_base = q6.ql.as_ptr().add(half * 512);
            let qh_base = q6.qh.as_ptr().add(half * 256);

            for sb in 0..4 {
                let mut acc_lo: [int32x4_t; ACC_SIZE] = std::mem::zeroed();
                let mut acc_hi: [int32x4_t; ACC_SIZE] = std::mem::zeroed();

                let q8_base_l = q8.qs.as_ptr().add(half * 512 + sb * 64);
                let q8_base_h = q8.qs.as_ptr().add(half * 512 + 256 + sb * 64);

                let mut q8_l: [int8x16_t; 4] = std::mem::zeroed();
                let mut q8_h: [int8x16_t; 4] = std::mem::zeroed();
                for k in 0..4 {
                    q8_l[k] = vld1q_s8(q8_base_l.add(16 * k));
                    q8_h[k] = vld1q_s8(q8_base_h.add(16 * k));
                }

                let ql_off_base = sb * 128;
                let qh_off_base = ql_off_base & 255;

                let mut q6_ql_0123: [uint8x16_t; 4] = std::mem::zeroed();
                let mut q6_ql_4567: [uint8x16_t; 4] = std::mem::zeroed();
                let mut q6_qh_0123: [uint8x16_t; 4] = std::mem::zeroed();
                let mut q6_qh_4567: [uint8x16_t; 4] = std::mem::zeroed();

                for k in 0..4 {
                    q6_ql_0123[k] = vld1q_u8(ql_base.add(ql_off_base + k * 32));
                    q6_ql_4567[k] =
                        vld1q_u8(ql_base.add(ql_off_base + k * 32 + 16));
                    q6_qh_0123[k] = vld1q_u8(qh_base.add(qh_off_base + k * 32));
                    q6_qh_4567[k] =
                        vld1q_u8(qh_base.add(qh_off_base + k * 32 + 16));
                }

                if sb > 1 {
                    for k in 0..4 {
                        q6_qh_0123[k] = vshrq_n_u8(q6_qh_0123[k], 2);
                        q6_qh_4567[k] = vshrq_n_u8(q6_qh_4567[k], 2);
                    }
                }

                for k in 0..4 {
                    let hbit_lo_0123 = vandq_u8(q6_qh_0123[k], mask_lo);
                    let hbit_hi_0123 = vandq_u8(q6_qh_0123[k], mask_hi);
                    let hbit_lo_4567 = vandq_u8(q6_qh_4567[k], mask_lo);
                    let hbit_hi_4567 = vandq_u8(q6_qh_4567[k], mask_hi);

                    let q6_0123_lo = vsubq_s8(
                        vreinterpretq_s8_u8(vsliq_n_u8(
                            vandq_u8(q6_ql_0123[k], m4b),
                            hbit_lo_0123,
                            4,
                        )),
                        m32s,
                    );
                    let q6_0123_hi = vsubq_s8(
                        vreinterpretq_s8_u8(vorrq_u8(
                            vshrq_n_u8(q6_ql_0123[k], 4),
                            hbit_hi_0123,
                        )),
                        m32s,
                    );

                    acc_lo[0] =
                        vdotq_laneq_s32(acc_lo[0], q6_0123_lo, q8_l[k], 0);
                    acc_lo[1] =
                        vdotq_laneq_s32(acc_lo[1], q6_0123_lo, q8_l[k], 1);
                    acc_lo[2] =
                        vdotq_laneq_s32(acc_lo[2], q6_0123_lo, q8_l[k], 2);
                    acc_lo[3] =
                        vdotq_laneq_s32(acc_lo[3], q6_0123_lo, q8_l[k], 3);

                    acc_hi[0] =
                        vdotq_laneq_s32(acc_hi[0], q6_0123_hi, q8_h[k], 0);
                    acc_hi[1] =
                        vdotq_laneq_s32(acc_hi[1], q6_0123_hi, q8_h[k], 1);
                    acc_hi[2] =
                        vdotq_laneq_s32(acc_hi[2], q6_0123_hi, q8_h[k], 2);
                    acc_hi[3] =
                        vdotq_laneq_s32(acc_hi[3], q6_0123_hi, q8_h[k], 3);

                    let q6_4567_lo = vsubq_s8(
                        vreinterpretq_s8_u8(vsliq_n_u8(
                            vandq_u8(q6_ql_4567[k], m4b),
                            hbit_lo_4567,
                            4,
                        )),
                        m32s,
                    );
                    let q6_4567_hi = vsubq_s8(
                        vreinterpretq_s8_u8(vorrq_u8(
                            vshrq_n_u8(q6_ql_4567[k], 4),
                            hbit_hi_4567,
                        )),
                        m32s,
                    );

                    acc_lo[4] =
                        vdotq_laneq_s32(acc_lo[4], q6_4567_lo, q8_l[k], 0);
                    acc_lo[5] =
                        vdotq_laneq_s32(acc_lo[5], q6_4567_lo, q8_l[k], 1);
                    acc_lo[6] =
                        vdotq_laneq_s32(acc_lo[6], q6_4567_lo, q8_l[k], 2);
                    acc_lo[7] =
                        vdotq_laneq_s32(acc_lo[7], q6_4567_lo, q8_l[k], 3);

                    acc_hi[4] =
                        vdotq_laneq_s32(acc_hi[4], q6_4567_hi, q8_h[k], 0);
                    acc_hi[5] =
                        vdotq_laneq_s32(acc_hi[5], q6_4567_hi, q8_h[k], 1);
                    acc_hi[6] =
                        vdotq_laneq_s32(acc_hi[6], q6_4567_hi, q8_h[k], 2);
                    acc_hi[7] =
                        vdotq_laneq_s32(acc_hi[7], q6_4567_hi, q8_h[k], 3);
                }

                let scale_idx_l = half * 8 + sb;
                let scale_idx_h = half * 8 + sb + 4;

                for g in 0..COL_GROUPS {
                    let scales_l16 = vld1_s16(
                        q6_scales.as_ptr().add(scale_idx_l * 8 + g * 4),
                    );
                    let scales_h16 = vld1_s16(
                        q6_scales.as_ptr().add(scale_idx_h * 8 + g * 4),
                    );
                    let scale_vec_l = vmovl_s16(scales_l16);
                    let scale_vec_h = vmovl_s16(scales_h16);
                    let acc_offset = g * Q8_K_BLOCKLEN;

                    for row in 0..Q8_K_BLOCKLEN {
                        let idx = row * 2 + g;
                        acc_s32[idx] = vmlaq_s32(
                            acc_s32[idx],
                            acc_lo[acc_offset + row],
                            scale_vec_l,
                        );
                        acc_s32[idx] = vmlaq_s32(
                            acc_s32[idx],
                            acc_hi[acc_offset + row],
                            scale_vec_h,
                        );
                    }
                }
            }
        }

        for row in 0..Q8_K_BLOCKLEN {
            let idx0 = 2 * row;
            let idx1 = 2 * row + 1;
            let acc_0123 = acc_s32[idx0];
            let acc_4567 = acc_s32[idx1];

            acc_f32[idx0] = vmlaq_f32(
                acc_f32[idx0],
                vcvtq_f32_s32(acc_0123),
                sbd_scale_0123[row],
            );
            acc_f32[idx1] = vmlaq_f32(
                acc_f32[idx1],
                vcvtq_f32_s32(acc_4567),
                sbd_scale_4567[row],
            );
        }
    }

    for i in 0..Q8_K_BLOCKLEN {
        let row = row_start + i;
        for j in 0..2 {
            let col = col_start + j * 4;
            let offset = row * params.out_features + col;
            vst1q_f32(params.output_ptr.add(offset), acc_f32[2 * i + j]);
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn gemm_q6_k_x8_q8_k_x4(
    weight: &[BlockQ6_Kx8],
    input: &[BlockQ8_Kx4],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_tokens: usize,
    n_threads: usize,
) {
    assert!(out_features % 8 == 0);
    assert!(in_features % QK_K == 0);
    assert!(n_tokens % 4 == 0);

    let nb = in_features / QK_K;
    let n_row_groups = out_features / 8;
    let n_token_groups = n_tokens / 4;

    let params = WorkParamsQ6K {
        weight_ptr: weight.as_ptr(),
        input_ptr: input.as_ptr(),
        output_ptr: output.as_mut_ptr(),
        nb,
        out_features,
        n_tokens,
    };

    crate::backend::thread_pool::parallel_stealing_raw(
        n_row_groups * n_token_groups,
        n_threads,
        gemm_q6_k_work_fn,
        &params as *const _ as *const u8,
    );
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemm_q6_k_x8_q8_k_x4(
    _weight: &[BlockQ6_Kx8],
    _input: &[BlockQ8_Kx4],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
    _n_tokens: usize,
    _n_threads: usize,
) {
    unimplemented!("Interleaved GEMM requires aarch64 with DOTPROD");
}

// ============================================================================
// Interleaved GEMV (Matrix-Vector multiplication)
// ============================================================================

/// Interleaved GEMV for Q6_K weights with Q8_K input
/// Computes 8 output columns at once, sharing the input vector
///
/// Parameters:
/// - weight: Interleaved weights (BlockQ6_Kx8), out_features must be multiple of 8
/// - input: Input vector (BlockQ8_K), NOT interleaved - single token
/// - output: Output vector (f32)
/// - out_features: Number of output features (must be multiple of 8)
/// - in_features: Number of input features (must be multiple of QK_K)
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

        // Two accumulator groups for columns 0-3 and 4-7
        let mut acc_f32_0 = vdupq_n_f32(0.0f32);
        let mut acc_f32_1 = vdupq_n_f32(0.0f32);

        for b in 0..nb {
            let q6 = &*q6_ptr.add(b);
            let q8 = &input[b];

            // Load block scales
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

            // Load all 16 scales (8 bytes per scale group, 16 groups total)
            let mut q6_scales: [i16; 128] = [0; 128];
            for i in 0..16 {
                let scales = vmovl_s8(vld1_s8(q6.scales.as_ptr().add(i * 8)));
                vst1q_s16(q6_scales.as_mut_ptr().add(i * 8), scales);
            }

            // Compute bias from bsums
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

            // Process two 128-value halves per superblock
            for half in 0..2 {
                let ql_base = q6.ql.as_ptr().add(half * 512);
                let qh_base = q6.qh.as_ptr().add(half * 256);

                for sb in 0..4 {
                    let q8_base_l = q8.qs.as_ptr().add(half * 128 + sb * 16);
                    let q8_base_h = q8_base_l.add(64);

                    // Load and duplicate q8 values (4 bytes duplicated across 16 lanes)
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

                    // Load ql and qh (4 vectors each)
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

                    // Adjust qh for subblocks 2 and 3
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

                    // Process column groups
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

            // Bias correction
            acc_0 = vsubq_s32(acc_0, bias_lo);
            acc_1 = vsubq_s32(acc_1, bias_hi);

            // Apply superblock scale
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

            // Load block scales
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

            // Load dmin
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

            // Process subblocks
            for sb in 0..4 {
                // Load scales and mins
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

                // Load q8 values
                let q8_qs_0 = vld1q_s8(q8.qs.as_ptr().add(sb * 64));
                let q8_qs_1 = vld1q_s8(q8.qs.as_ptr().add(sb * 64 + 16));
                let q8_qs_2 = vld1q_s8(q8.qs.as_ptr().add(sb * 64 + 32));
                let q8_qs_3 = vld1q_s8(q8.qs.as_ptr().add(sb * 64 + 48));

                // Load q4 columns (8 columns per interleaved block)
                let q4_cols_0 = vld1q_u8(q4.qs.as_ptr().add(sb * QK_K));
                let q4_cols_1 = vld1q_u8(q4.qs.as_ptr().add(sb * QK_K + 16));
                let q4_cols_2 = vld1q_u8(q4.qs.as_ptr().add(sb * QK_K + 32));
                let q4_cols_3 = vld1q_u8(q4.qs.as_ptr().add(sb * QK_K + 48));
                let q4_cols_4 = vld1q_u8(q4.qs.as_ptr().add(sb * QK_K + 64));
                let q4_cols_5 = vld1q_u8(q4.qs.as_ptr().add(sb * QK_K + 80));
                let q4_cols_6 = vld1q_u8(q4.qs.as_ptr().add(sb * QK_K + 96));
                let q4_cols_7 = vld1q_u8(q4.qs.as_ptr().add(sb * QK_K + 112));

                // Process column groups
                for g in 0..2 {
                    let mut acc_lo = vdupq_n_s32(0);
                    let mut acc_hi = vdupq_n_s32(0);

                    let q8_0 = if g == 0 { q8_qs_0 } else { q8_qs_2 };
                    let q8_1 = if g == 0 { q8_qs_1 } else { q8_qs_3 };

                    let cols_start = g * 4;

                    // Process low nibbles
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

                    // Process high nibbles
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

                    // Scales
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

                // Bias from bsums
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

            // Bias correction
            acc_0 = vsubq_s32(acc_0, bias_acc_0);
            acc_1 = vsubq_s32(acc_1, bias_acc_1);

            // Apply superblock scale and mins
            let w_0123 = vmulq_f32(vcvtq_f32_s32(acc_0), sb_scale_0);
            let w_4567 = vmulq_f32(vcvtq_f32_s32(acc_1), sb_scale_1);

            // Add min correction (subtract because mins are negative bias)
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

/// Interleaved GEMV for Q5_K weights with Q8_K input
/// Follows llama.cpp's ggml_gemv_q5_K_8x4_q8_K implementation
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

    const COL_GROUPS: usize = 2; // ncols_interleaved / 4 = 8 / 4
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

            // Load block scales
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

            // Load dmin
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

            // Bias accumulators for each column group
            let mut bias_acc: [int32x4_t; 2] = [vdupq_n_s32(0); 2];

            // Pre-load bsums - pairwise add leaves 8 bsums for the entire block
            let bsums = vpaddq_s16(
                vld1q_s16(q8.bsums.as_ptr()),
                vld1q_s16(q8.bsums.as_ptr().add(8)),
            );
            let mut bsums_arr: [i16; 8] = [0; 8];
            vst1q_s16(bsums_arr.as_mut_ptr(), bsums);

            // Pre-load qh for all columns and column groups
            // qh layout: column 0 has 32 bytes, column 1 has 32 bytes, etc.
            // For each column group c, for each column i (0-7), load 16 bytes
            // qh[c][i] = q5.qh[i * 32 + 16 * c]
            let mut qh: [[uint8x16_t; 8]; COL_GROUPS] =
                [[vdupq_n_u8(0); 8]; COL_GROUPS];
            for c in 0..COL_GROUPS {
                for i in 0..8 {
                    qh[c][i] = vld1q_u8(q5.qh.as_ptr().add(i * 32 + 16 * c));
                }
            }

            // Process subblocks
            for sb in 0..4 {
                // Load scales and mins for this subblock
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

                // Load q8 values for this subblock (4 x 16 bytes = 64 bytes)
                let q8_qs: [int8x16_t; 4] = [
                    vld1q_s8(q8.qs.as_ptr().add(sb * 64)),
                    vld1q_s8(q8.qs.as_ptr().add(sb * 64 + 16)),
                    vld1q_s8(q8.qs.as_ptr().add(sb * 64 + 32)),
                    vld1q_s8(q8.qs.as_ptr().add(sb * 64 + 48)),
                ];

                // Accumulators for each column group
                let mut acc_lo: [int32x4_t; COL_GROUPS] =
                    [vdupq_n_s32(0); COL_GROUPS];
                let mut acc_hi: [int32x4_t; COL_GROUPS] =
                    [vdupq_n_s32(0); COL_GROUPS];

                // Process each column group
                for c in 0..COL_GROUPS {
                    // Q5_K bit extraction following llama.cpp:
                    // hbit_lo = qh & 1  (bit 0 for low nibble)
                    // hbit_hi = (qh & 2) << 3  (bit 1 shifted to bit 4 for high nibble)
                    // qh >>= 2 for next iteration
                    // q5_lo = (qs & 0x0F) | (hbit_lo << 4)
                    // q5_hi = (qs >> 4) | hbit_hi

                    let mut q5_lo: [int8x16_t; 8] = [vdupq_n_s8(0); 8];
                    let mut q5_hi: [int8x16_t; 8] = [vdupq_n_s8(0); 8];

                    for i in 0..8 {
                        // Load 16 bytes of qs for column i
                        // qs layout: q5.qs[sb * 256 + i * 32 + 16 * c]
                        let q5_cols = vld1q_u8(
                            q5.qs.as_ptr().add(sb * QK_K + i * 32 + 16 * c),
                        );

                        // Extract hbit_lo and hbit_hi from qh
                        let hbit_lo = vandq_u8(qh[c][i], mone);
                        let hbit_hi = vshlq_n_u8(vandq_u8(qh[c][i], mtwo), 3);
                        qh[c][i] = vshrq_n_u8(qh[c][i], 2);

                        // Form 5-bit signed values
                        // Low nibble: (qs & 0x0F) | (hbit_lo << 4)
                        q5_lo[i] = vreinterpretq_s8_u8(vsliq_n_u8(
                            vandq_u8(q5_cols, m4b),
                            hbit_lo,
                            4,
                        ));
                        // High nibble: (qs >> 4) | hbit_hi
                        q5_hi[i] = vreinterpretq_s8_u8(vorrq_u8(
                            vshrq_n_u8(q5_cols, 4),
                            hbit_hi,
                        ));
                    }

                    // Dot product for low nibbles (first 32 elements)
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

                    // Dot product for high nibbles (last 32 elements)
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

                // Apply scales and accumulate
                // Column group 0 (columns 0-3): use q5sb_scales_0 for lo, q5sb_scales_1 for hi
                let sc_0123_lo = vget_low_s16(q5sb_scales_0);
                let sc_0123_hi = vget_low_s16(q5sb_scales_1);
                let sumf_0123 = vcvtq_f32_s32(vaddq_s32(
                    vmulq_s32(vmovl_s16(sc_0123_lo), acc_lo[0]),
                    vmulq_s32(vmovl_s16(sc_0123_hi), acc_hi[0]),
                ));
                acc_f32[0] = vfmaq_f32(acc_f32[0], sb_scale_0, sumf_0123);

                // Column group 1 (columns 4-7): use high halves
                let sc_4567_lo = vget_high_s16(q5sb_scales_0);
                let sc_4567_hi = vget_high_s16(q5sb_scales_1);
                let sumf_4567 = vcvtq_f32_s32(vaddq_s32(
                    vmulq_s32(vmovl_s16(sc_4567_lo), acc_lo[1]),
                    vmulq_s32(vmovl_s16(sc_4567_hi), acc_hi[1]),
                ));
                acc_f32[1] = vfmaq_f32(acc_f32[1], sb_scale_1, sumf_4567);

                // Bias correction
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

            // Apply bias correction to accumulators
            acc_f32[0] =
                vmlsq_f32(acc_f32[0], vcvtq_f32_s32(bias_acc[0]), sb_min_0);
            acc_f32[1] =
                vmlsq_f32(acc_f32[1], vcvtq_f32_s32(bias_acc[1]), sb_min_1);
        }

        // Store results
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

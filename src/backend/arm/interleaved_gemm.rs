// Interleaved GEMM kernels for Q4_K, Q5_K, and Q6_K quantization formats
// Uses 8-column interleaved weights and 4-row interleaved inputs

use crate::types::{BlockQ4_K, BlockQ4_Kx8, BlockQ5_K, BlockQ5_Kx8, BlockQ6_K, BlockQ6_Kx8, BlockQ8_K, BlockQ8_Kx4, QK_K};
#[cfg(target_arch = "aarch64")]
use crate::types::fp16_to_fp32;

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

/// Decode BlockQ5_Kx8 scales and mins (follows llama.cpp's decode_q_Kx8_6bit_scales)
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn decode_scales_mins(scales_in: *const u8, out_mins: &mut int16x8_t, out_scales: &mut [i8; 8]) {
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
        8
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
            fp16_to_fp32(q5.d[0]), fp16_to_fp32(q5.d[1]),
            fp16_to_fp32(q5.d[2]), fp16_to_fp32(q5.d[3]),
            fp16_to_fp32(q5.d[4]), fp16_to_fp32(q5.d[5]),
            fp16_to_fp32(q5.d[6]), fp16_to_fp32(q5.d[7]),
        ];
        let dmin_vals: [f32; 8] = [
            fp16_to_fp32(q5.dmin[0]), fp16_to_fp32(q5.dmin[1]),
            fp16_to_fp32(q5.dmin[2]), fp16_to_fp32(q5.dmin[3]),
            fp16_to_fp32(q5.dmin[4]), fp16_to_fp32(q5.dmin[5]),
            fp16_to_fp32(q5.dmin[6]), fp16_to_fp32(q5.dmin[7]),
        ];

        let q8_d = vld1q_f32(q8.d.as_ptr());

        let mut sbd_scale_0123: [float32x4_t; Q8_K_BLOCKLEN] = [vdupq_n_f32(0.0); Q8_K_BLOCKLEN];
        let mut sbd_scale_4567: [float32x4_t; Q8_K_BLOCKLEN] = [vdupq_n_f32(0.0); Q8_K_BLOCKLEN];
        let mut sbd_min_0123: [float32x4_t; Q8_K_BLOCKLEN] = [vdupq_n_f32(0.0); Q8_K_BLOCKLEN];
        let mut sbd_min_4567: [float32x4_t; Q8_K_BLOCKLEN] = [vdupq_n_f32(0.0); Q8_K_BLOCKLEN];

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
            vpaddq_s16(vld1q_s16(q8.bsums.as_ptr().add(0)), vld1q_s16(q8.bsums.as_ptr().add(8))),
            vpaddq_s16(vld1q_s16(q8.bsums.as_ptr().add(16)), vld1q_s16(q8.bsums.as_ptr().add(24))),
            vpaddq_s16(vld1q_s16(q8.bsums.as_ptr().add(32)), vld1q_s16(q8.bsums.as_ptr().add(40))),
            vpaddq_s16(vld1q_s16(q8.bsums.as_ptr().add(48)), vld1q_s16(q8.bsums.as_ptr().add(56))),
        ];
        let mut bsums_arr: [[i16; 8]; Q8_K_BLOCKLEN] = [[0; 8]; Q8_K_BLOCKLEN];
        for row in 0..Q8_K_BLOCKLEN {
            vst1q_s16(bsums_arr[row].as_mut_ptr(), bsums[row]);
        }

        let mut bias_acc: [int32x4_t; ACC_SIZE] = [vdupq_n_s32(0); ACC_SIZE];

        let qh_base = q5.qh.as_ptr();
        let mut qh: [[uint8x16_t; 8]; COL_GROUPS] = [[vdupq_n_u8(0); 8]; COL_GROUPS];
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

            decode_scales_mins(q5.scales.as_ptr().add(sb * 24), &mut q5sb_mins[0], &mut q5sb_scales[0]);
            decode_scales_mins(q5.scales.as_ptr().add(sb * 24 + 12), &mut q5sb_mins[1], &mut q5sb_scales[1]);

            let q5sb_scales_0 = vmovl_s8(vld1_s8(&q5sb_scales[0][0]));
            let q5sb_scales_1 = vmovl_s8(vld1_s8(&q5sb_scales[1][0]));

            for k in 0..8 {
                let q8_blk0 = vld1q_s8(q8.qs.as_ptr().add(sb * 256 + 16 * k));
                let q8_blk1 = vld1q_s8(q8.qs.as_ptr().add(sb * 256 + 16 * k + 128));

                let q5_0123 = vld1q_u8(q5.qs.as_ptr().add(sb * QK_K + 32 * k));
                let q5_4567 = vld1q_u8(q5.qs.as_ptr().add(sb * QK_K + 32 * k + 16));

                let hbit_lo_0123 = vandq_u8(qh[0][k], mone);
                let hbit_hi_0123 = vshlq_n_u8(vandq_u8(qh[0][k], mtwo), 3);
                qh[0][k] = vshrq_n_u8(qh[0][k], 2);

                let hbit_lo_4567 = vandq_u8(qh[1][k], mone);
                let hbit_hi_4567 = vshlq_n_u8(vandq_u8(qh[1][k], mtwo), 3);
                qh[1][k] = vshrq_n_u8(qh[1][k], 2);

                let q5_0123_lo = vreinterpretq_s8_u8(vsliq_n_u8(vandq_u8(q5_0123, m4b), hbit_lo_0123, 4));
                let q5_0123_hi = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q5_0123, 4), hbit_hi_0123));

                let q5_4567_lo = vreinterpretq_s8_u8(vsliq_n_u8(vandq_u8(q5_4567, m4b), hbit_lo_4567, 4));
                let q5_4567_hi = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q5_4567, 4), hbit_hi_4567));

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

                bias_acc[2 * row] = vmlal_s16(bias_acc[2 * row], bsums_vec_lo, vget_low_s16(q5sb_mins[0]));
                bias_acc[2 * row] = vmlal_s16(bias_acc[2 * row], bsums_vec_hi, vget_low_s16(q5sb_mins[1]));
                bias_acc[2 * row + 1] = vmlal_s16(bias_acc[2 * row + 1], bsums_vec_lo, vget_high_s16(q5sb_mins[0]));
                bias_acc[2 * row + 1] = vmlal_s16(bias_acc[2 * row + 1], bsums_vec_hi, vget_high_s16(q5sb_mins[1]));

                let sumf_0123 = vcvtq_f32_s32(vaddq_s32(
                    vmulq_s32(vmovl_s16(sc_0123_lo), acc_lo[2 * row]),
                    vmulq_s32(vmovl_s16(sc_0123_hi), acc_hi[2 * row])
                ));
                acc_f32[2 * row] = vfmaq_f32(acc_f32[2 * row], sbd_scale_0123[row], sumf_0123);

                let sumf_4567 = vcvtq_f32_s32(vaddq_s32(
                    vmulq_s32(vmovl_s16(sc_4567_lo), acc_lo[2 * row + 1]),
                    vmulq_s32(vmovl_s16(sc_4567_hi), acc_hi[2 * row + 1])
                ));
                acc_f32[2 * row + 1] = vfmaq_f32(acc_f32[2 * row + 1], sbd_scale_4567[row], sumf_4567);
            }
        }

        for row in 0..Q8_K_BLOCKLEN {
            acc_f32[2 * row] = vmlsq_f32(acc_f32[2 * row], vcvtq_f32_s32(bias_acc[2 * row]), sbd_min_0123[row]);
            acc_f32[2 * row + 1] = vmlsq_f32(acc_f32[2 * row + 1], vcvtq_f32_s32(bias_acc[2 * row + 1]), sbd_min_4567[row]);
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
    let input_interleaved = crate::backend::arm::repack::repack_input_q8_k(input, n_tokens, in_features);
    gemm_q5_k_x8_q8_k_x4(weight, &input_interleaved, output, out_features, in_features, n_tokens, n_threads);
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
            fp16_to_fp32(q4.d[0]), fp16_to_fp32(q4.d[1]),
            fp16_to_fp32(q4.d[2]), fp16_to_fp32(q4.d[3]),
            fp16_to_fp32(q4.d[4]), fp16_to_fp32(q4.d[5]),
            fp16_to_fp32(q4.d[6]), fp16_to_fp32(q4.d[7]),
        ];
        let dmin_vals: [f32; 8] = [
            fp16_to_fp32(q4.dmin[0]), fp16_to_fp32(q4.dmin[1]),
            fp16_to_fp32(q4.dmin[2]), fp16_to_fp32(q4.dmin[3]),
            fp16_to_fp32(q4.dmin[4]), fp16_to_fp32(q4.dmin[5]),
            fp16_to_fp32(q4.dmin[6]), fp16_to_fp32(q4.dmin[7]),
        ];

        let q8_d = vld1q_f32(q8.d.as_ptr());

        let mut sbd_scale_0123: [float32x4_t; Q8_K_BLOCKLEN] = [vdupq_n_f32(0.0); Q8_K_BLOCKLEN];
        let mut sbd_scale_4567: [float32x4_t; Q8_K_BLOCKLEN] = [vdupq_n_f32(0.0); Q8_K_BLOCKLEN];
        let mut sbd_min_0123: [float32x4_t; Q8_K_BLOCKLEN] = [vdupq_n_f32(0.0); Q8_K_BLOCKLEN];
        let mut sbd_min_4567: [float32x4_t; Q8_K_BLOCKLEN] = [vdupq_n_f32(0.0); Q8_K_BLOCKLEN];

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
            vpaddq_s16(vld1q_s16(q8.bsums.as_ptr().add(0)), vld1q_s16(q8.bsums.as_ptr().add(8))),
            vpaddq_s16(vld1q_s16(q8.bsums.as_ptr().add(16)), vld1q_s16(q8.bsums.as_ptr().add(24))),
            vpaddq_s16(vld1q_s16(q8.bsums.as_ptr().add(32)), vld1q_s16(q8.bsums.as_ptr().add(40))),
            vpaddq_s16(vld1q_s16(q8.bsums.as_ptr().add(48)), vld1q_s16(q8.bsums.as_ptr().add(56))),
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

            decode_scales_mins(q4.scales.as_ptr().add(sb * 24), &mut q4sb_mins[0], &mut q4sb_scales[0]);
            decode_scales_mins(q4.scales.as_ptr().add(sb * 24 + 12), &mut q4sb_mins[1], &mut q4sb_scales[1]);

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
                let q8_blk1 = vld1q_s8(q8.qs.as_ptr().add(sb * 256 + 16 * k + 128));

                // Load Q4 data for 8 columns (interleaved)
                // Same pattern as Q5_K: sb*256 + 32*k gives blocks 0-3 data
                // sb*256 + 32*k + 16 gives blocks 4-7 data
                let q4_0123 = vld1q_u8(q4.qs.as_ptr().add(sb * QK_K + 32 * k));
                let q4_4567 = vld1q_u8(q4.qs.as_ptr().add(sb * QK_K + 32 * k + 16));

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

                bias_acc[2 * row] = vmlal_s16(bias_acc[2 * row], bsums_vec_lo, vget_low_s16(q4sb_mins[0]));
                bias_acc[2 * row] = vmlal_s16(bias_acc[2 * row], bsums_vec_hi, vget_low_s16(q4sb_mins[1]));
                bias_acc[2 * row + 1] = vmlal_s16(bias_acc[2 * row + 1], bsums_vec_lo, vget_high_s16(q4sb_mins[0]));
                bias_acc[2 * row + 1] = vmlal_s16(bias_acc[2 * row + 1], bsums_vec_hi, vget_high_s16(q4sb_mins[1]));

                let sumf_0123 = vcvtq_f32_s32(vaddq_s32(
                    vmulq_s32(vmovl_s16(sc_0123_lo), acc_lo[2 * row]),
                    vmulq_s32(vmovl_s16(sc_0123_hi), acc_hi[2 * row])
                ));
                acc_f32[2 * row] = vfmaq_f32(acc_f32[2 * row], sbd_scale_0123[row], sumf_0123);

                let sumf_4567 = vcvtq_f32_s32(vaddq_s32(
                    vmulq_s32(vmovl_s16(sc_4567_lo), acc_lo[2 * row + 1]),
                    vmulq_s32(vmovl_s16(sc_4567_hi), acc_hi[2 * row + 1])
                ));
                acc_f32[2 * row + 1] = vfmaq_f32(acc_f32[2 * row + 1], sbd_scale_4567[row], sumf_4567);
            }
        }

        // Apply min correction
        for row in 0..Q8_K_BLOCKLEN {
            acc_f32[2 * row] = vmlsq_f32(acc_f32[2 * row], vcvtq_f32_s32(bias_acc[2 * row]), sbd_min_0123[row]);
            acc_f32[2 * row + 1] = vmlsq_f32(acc_f32[2 * row + 1], vcvtq_f32_s32(bias_acc[2 * row + 1]), sbd_min_4567[row]);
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
                    q6_ql_4567[k] = vld1q_u8(ql_base.add(ql_off_base + k * 32 + 16));
                    q6_qh_0123[k] = vld1q_u8(qh_base.add(qh_off_base + k * 32));
                    q6_qh_4567[k] = vld1q_u8(qh_base.add(qh_off_base + k * 32 + 16));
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
                        vreinterpretq_s8_u8(vsliq_n_u8(vandq_u8(q6_ql_0123[k], m4b), hbit_lo_0123, 4)),
                        m32s
                    );
                    let q6_0123_hi = vsubq_s8(
                        vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6_ql_0123[k], 4), hbit_hi_0123)),
                        m32s
                    );

                    acc_lo[0] = vdotq_laneq_s32(acc_lo[0], q6_0123_lo, q8_l[k], 0);
                    acc_lo[1] = vdotq_laneq_s32(acc_lo[1], q6_0123_lo, q8_l[k], 1);
                    acc_lo[2] = vdotq_laneq_s32(acc_lo[2], q6_0123_lo, q8_l[k], 2);
                    acc_lo[3] = vdotq_laneq_s32(acc_lo[3], q6_0123_lo, q8_l[k], 3);

                    acc_hi[0] = vdotq_laneq_s32(acc_hi[0], q6_0123_hi, q8_h[k], 0);
                    acc_hi[1] = vdotq_laneq_s32(acc_hi[1], q6_0123_hi, q8_h[k], 1);
                    acc_hi[2] = vdotq_laneq_s32(acc_hi[2], q6_0123_hi, q8_h[k], 2);
                    acc_hi[3] = vdotq_laneq_s32(acc_hi[3], q6_0123_hi, q8_h[k], 3);

                    let q6_4567_lo = vsubq_s8(
                        vreinterpretq_s8_u8(vsliq_n_u8(vandq_u8(q6_ql_4567[k], m4b), hbit_lo_4567, 4)),
                        m32s
                    );
                    let q6_4567_hi = vsubq_s8(
                        vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6_ql_4567[k], 4), hbit_hi_4567)),
                        m32s
                    );

                    acc_lo[4] = vdotq_laneq_s32(acc_lo[4], q6_4567_lo, q8_l[k], 0);
                    acc_lo[5] = vdotq_laneq_s32(acc_lo[5], q6_4567_lo, q8_l[k], 1);
                    acc_lo[6] = vdotq_laneq_s32(acc_lo[6], q6_4567_lo, q8_l[k], 2);
                    acc_lo[7] = vdotq_laneq_s32(acc_lo[7], q6_4567_lo, q8_l[k], 3);

                    acc_hi[4] = vdotq_laneq_s32(acc_hi[4], q6_4567_hi, q8_h[k], 0);
                    acc_hi[5] = vdotq_laneq_s32(acc_hi[5], q6_4567_hi, q8_h[k], 1);
                    acc_hi[6] = vdotq_laneq_s32(acc_hi[6], q6_4567_hi, q8_h[k], 2);
                    acc_hi[7] = vdotq_laneq_s32(acc_hi[7], q6_4567_hi, q8_h[k], 3);
                }

                let scale_idx_l = half * 8 + sb;
                let scale_idx_h = half * 8 + sb + 4;

                for g in 0..COL_GROUPS {
                    let scales_l16 = vld1_s16(q6_scales.as_ptr().add(scale_idx_l * 8 + g * 4));
                    let scales_h16 = vld1_s16(q6_scales.as_ptr().add(scale_idx_h * 8 + g * 4));
                    let scale_vec_l = vmovl_s16(scales_l16);
                    let scale_vec_h = vmovl_s16(scales_h16);
                    let acc_offset = g * Q8_K_BLOCKLEN;

                    for row in 0..Q8_K_BLOCKLEN {
                        let idx = row * 2 + g;
                        acc_s32[idx] = vmlaq_s32(acc_s32[idx], acc_lo[acc_offset + row], scale_vec_l);
                        acc_s32[idx] = vmlaq_s32(acc_s32[idx], acc_hi[acc_offset + row], scale_vec_h);
                    }
                }
            }
        }

        for row in 0..Q8_K_BLOCKLEN {
            let idx0 = 2 * row;
            let idx1 = 2 * row + 1;
            let acc_0123 = acc_s32[idx0];
            let acc_4567 = acc_s32[idx1];

            acc_f32[idx0] = vmlaq_f32(acc_f32[idx0], vcvtq_f32_s32(acc_0123), sbd_scale_0123[row]);
            acc_f32[idx1] = vmlaq_f32(acc_f32[idx1], vcvtq_f32_s32(acc_4567), sbd_scale_4567[row]);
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

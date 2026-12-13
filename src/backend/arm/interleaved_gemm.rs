// Interleaved GEMM kernels for Q4_K, Q5_K, Q6_K and IQ4_NL quantization formats
// Uses 8-column interleaved weights and 4-row interleaved inputs

#[cfg(target_arch = "aarch64")]
use crate::types::fp16_to_fp32;
use crate::types::{
    BlockIQ4NLx4, BlockIQ4NLx8, BlockQ1_0x4, BlockQ2_Kx8, BlockQ4_Kx8,
    BlockQ5_Kx8, BlockQ6_Kx8, BlockQ8_0x4, BlockQ8_Kx4, QK_K,
};

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

/// Decode BlockQ5_Kx8 scales and mins (follows reference's decode_q_Kx8_6bit_scales)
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

/// Work parameters for Q5_K interleaved GEMM
#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct WorkParamsQ5K {
    weight_ptr: *const BlockQ5_Kx8,
    input_ptr: *const BlockQ8_Kx4,
    output_ptr: *mut f32,
    nb: usize,
    out_features: usize,
    n_tokens: usize,
}

/// Q5_K work function - simplified to process tokens separately for correctness
/// Each task processes one token group (4 tokens) for one row group (8 columns)
#[cfg(target_arch = "aarch64")]
unsafe fn gemm_q5_k_work_fn(task_idx: usize, _tid: usize, data: *const u8) {
    let params = &*(data as *const WorkParamsQ5K);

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

    // Per-token accumulators for columns 0-7
    // acc_tok[tok][col] where col 0-3 are columns 0-3, col 4-7 are columns 4-7
    let mut acc_f32: [[float32x4_t; 2]; 4] = [[vdupq_n_f32(0.0); 2]; 4];
    let mut bias_acc: [[int32x4_t; 2]; 4] = [[vdupq_n_s32(0); 2]; 4];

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

        let q5_d_0 = vld1q_f32(d_vals.as_ptr());
        let q5_d_1 = vld1q_f32(d_vals.as_ptr().add(4));
        let q5_dmin_0 = vld1q_f32(dmin_vals.as_ptr());
        let q5_dmin_1 = vld1q_f32(dmin_vals.as_ptr().add(4));
        let q8_d = vld1q_f32(q8.d.as_ptr());

        // Per-token scales
        let sbd_scale_0: [float32x4_t; 4] = [
            vmulq_laneq_f32(q5_d_0, q8_d, 0),
            vmulq_laneq_f32(q5_d_0, q8_d, 1),
            vmulq_laneq_f32(q5_d_0, q8_d, 2),
            vmulq_laneq_f32(q5_d_0, q8_d, 3),
        ];
        let sbd_scale_1: [float32x4_t; 4] = [
            vmulq_laneq_f32(q5_d_1, q8_d, 0),
            vmulq_laneq_f32(q5_d_1, q8_d, 1),
            vmulq_laneq_f32(q5_d_1, q8_d, 2),
            vmulq_laneq_f32(q5_d_1, q8_d, 3),
        ];
        let sbd_min_0: [float32x4_t; 4] = [
            vmulq_laneq_f32(q5_dmin_0, q8_d, 0),
            vmulq_laneq_f32(q5_dmin_0, q8_d, 1),
            vmulq_laneq_f32(q5_dmin_0, q8_d, 2),
            vmulq_laneq_f32(q5_dmin_0, q8_d, 3),
        ];
        let sbd_min_1: [float32x4_t; 4] = [
            vmulq_laneq_f32(q5_dmin_1, q8_d, 0),
            vmulq_laneq_f32(q5_dmin_1, q8_d, 1),
            vmulq_laneq_f32(q5_dmin_1, q8_d, 2),
            vmulq_laneq_f32(q5_dmin_1, q8_d, 3),
        ];

        // Load bsums for each token from interleaved format
        // BlockQ8_Kx4 bsums layout (reference NEON):
        // bsums[0..15] = token 0's 16 bsums
        // bsums[16..31] = token 1's 16 bsums
        // bsums[32..47] = token 2's 16 bsums
        // bsums[48..63] = token 3's 16 bsums
        // Apply vpaddq_s16 to pairwise add, converting 16 bsums to 8
        // This matches reference's bsums preprocessing
        let bsums_ptr = q8.bsums.as_ptr();
        let bsums: [int16x8_t; 4] = [
            vpaddq_s16(
                vld1q_s16(bsums_ptr.add(16 * 0)),
                vld1q_s16(bsums_ptr.add(16 * 0 + 8)),
            ),
            vpaddq_s16(
                vld1q_s16(bsums_ptr.add(16 * 1)),
                vld1q_s16(bsums_ptr.add(16 * 1 + 8)),
            ),
            vpaddq_s16(
                vld1q_s16(bsums_ptr.add(16 * 2)),
                vld1q_s16(bsums_ptr.add(16 * 2 + 8)),
            ),
            vpaddq_s16(
                vld1q_s16(bsums_ptr.add(16 * 3)),
                vld1q_s16(bsums_ptr.add(16 * 3 + 8)),
            ),
        ];
        // Store to array: bsums_arr[sb][row * 2] and bsums_arr[sb][row * 2 + 1]
        // where sb is subblock and row is token
        let mut bsums_arr: [[i16; 8]; 4] = [[0; 8]; 4];
        for row in 0..4 {
            vst1q_s16(bsums_arr[row].as_mut_ptr(), bsums[row]);
        }

        // Load qh for all columns
        let mut qh: [[uint8x16_t; 8]; 2] = [[vdupq_n_u8(0); 8]; 2];
        for c in 0..2 {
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

            // Integer accumulators for dot products (per subblock)
            // acc_lo[0-3] for tokens 0-3, columns 0-3 (low nibble)
            // acc_lo[4-7] for tokens 0-3, columns 4-7 (low nibble)
            // acc_hi[0-3] for tokens 0-3, columns 0-3 (high nibble)
            // acc_hi[4-7] for tokens 0-3, columns 4-7 (high nibble)
            let mut acc_lo: [int32x4_t; 8] = [vdupq_n_s32(0); 8];
            let mut acc_hi: [int32x4_t; 8] = [vdupq_n_s32(0); 8];

            // Load q8 values for this subblock
            // Following reference's NEON layout:
            // q8_blk0 at sb*256 + 16*k (elements 0-127)
            // q8_blk1 at sb*256 + 16*k + 128 (elements 128-255)
            // With blck_size_interleave=4, each 16-byte block has:
            // - bytes 0-3: token 0 elements
            // - bytes 4-7: token 1 elements
            // - bytes 8-11: token 2 elements
            // - bytes 12-15: token 3 elements
            const READS_PER_SB: usize = 8;
            for k in 0..READS_PER_SB {
                let q8_blk0 = vld1q_s8(q8.qs.as_ptr().add(sb * 256 + 16 * k));
                let q8_blk1 =
                    vld1q_s8(q8.qs.as_ptr().add(sb * 256 + 16 * k + 128));

                // Load Q5 values for columns 0-3 and 4-7
                let q5_0123 = vld1q_u8(q5.qs.as_ptr().add(sb * QK_K + 32 * k));
                let q5_4567 =
                    vld1q_u8(q5.qs.as_ptr().add(sb * QK_K + 32 * k + 16));

                // Decode Q5 high bits
                let hbit_lo_0123 = vandq_u8(qh[0][k], mone);
                let hbit_hi_0123 = vshlq_n_u8(vandq_u8(qh[0][k], mtwo), 3);
                qh[0][k] = vshrq_n_u8(qh[0][k], 2);
                let hbit_lo_4567 = vandq_u8(qh[1][k], mone);
                let hbit_hi_4567 = vshlq_n_u8(vandq_u8(qh[1][k], mtwo), 3);
                qh[1][k] = vshrq_n_u8(qh[1][k], 2);

                // Decode Q5 values (low and high nibbles)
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

                // Process columns 0-3, tokens 0-3
                // Token 0
                acc_lo[0] = vdotq_laneq_s32(acc_lo[0], q5_0123_lo, q8_blk0, 0);
                acc_hi[0] = vdotq_laneq_s32(acc_hi[0], q5_0123_hi, q8_blk1, 0);
                // Token 1
                acc_lo[1] = vdotq_laneq_s32(acc_lo[1], q5_0123_lo, q8_blk0, 1);
                acc_hi[1] = vdotq_laneq_s32(acc_hi[1], q5_0123_hi, q8_blk1, 1);
                // Token 2
                acc_lo[2] = vdotq_laneq_s32(acc_lo[2], q5_0123_lo, q8_blk0, 2);
                acc_hi[2] = vdotq_laneq_s32(acc_hi[2], q5_0123_hi, q8_blk1, 2);
                // Token 3
                acc_lo[3] = vdotq_laneq_s32(acc_lo[3], q5_0123_lo, q8_blk0, 3);
                acc_hi[3] = vdotq_laneq_s32(acc_hi[3], q5_0123_hi, q8_blk1, 3);

                // Process columns 4-7, tokens 0-3
                // Token 0
                acc_lo[4] = vdotq_laneq_s32(acc_lo[4], q5_4567_lo, q8_blk0, 0);
                acc_hi[4] = vdotq_laneq_s32(acc_hi[4], q5_4567_hi, q8_blk1, 0);
                // Token 1
                acc_lo[5] = vdotq_laneq_s32(acc_lo[5], q5_4567_lo, q8_blk0, 1);
                acc_hi[5] = vdotq_laneq_s32(acc_hi[5], q5_4567_hi, q8_blk1, 1);
                // Token 2
                acc_lo[6] = vdotq_laneq_s32(acc_lo[6], q5_4567_lo, q8_blk0, 2);
                acc_hi[6] = vdotq_laneq_s32(acc_hi[6], q5_4567_hi, q8_blk1, 2);
                // Token 3
                acc_lo[7] = vdotq_laneq_s32(acc_lo[7], q5_4567_lo, q8_blk0, 3);
                acc_hi[7] = vdotq_laneq_s32(acc_hi[7], q5_4567_hi, q8_blk1, 3);
            }

            // Apply scales and accumulate to float
            // Columns 0-3: acc_lo[0-3], acc_hi[0-3] for tokens 0-3
            // Columns 4-7: acc_lo[4-7], acc_hi[4-7] for tokens 0-3
            for tok in 0..4 {
                // Columns 0-3 (low scales)
                let sumf_0 = vcvtq_f32_s32(vaddq_s32(
                    vmulq_s32(
                        vmovl_s16(vget_low_s16(q5sb_scales_0)),
                        acc_lo[tok],
                    ),
                    vmulq_s32(
                        vmovl_s16(vget_low_s16(q5sb_scales_1)),
                        acc_hi[tok],
                    ),
                ));
                // Columns 4-7 (high scales)
                let sumf_1 = vcvtq_f32_s32(vaddq_s32(
                    vmulq_s32(
                        vmovl_s16(vget_high_s16(q5sb_scales_0)),
                        acc_lo[tok + 4],
                    ),
                    vmulq_s32(
                        vmovl_s16(vget_high_s16(q5sb_scales_1)),
                        acc_hi[tok + 4],
                    ),
                ));
                acc_f32[tok][0] =
                    vfmaq_f32(acc_f32[tok][0], sbd_scale_0[tok], sumf_0);
                acc_f32[tok][1] =
                    vfmaq_f32(acc_f32[tok][1], sbd_scale_1[tok], sumf_1);

                // Bias correction - use pairwise-added bsums
                // bsums_arr[token][8 pairwise bsums], for GEMM subblock sb use indices 2*sb and 2*sb+1
                let bsums_lo = vdup_n_s16(bsums_arr[tok][2 * sb]);
                let bsums_hi = vdup_n_s16(bsums_arr[tok][2 * sb + 1]);
                bias_acc[tok][0] = vmlal_s16(
                    bias_acc[tok][0],
                    bsums_lo,
                    vget_low_s16(q5sb_mins[0]),
                );
                bias_acc[tok][0] = vmlal_s16(
                    bias_acc[tok][0],
                    bsums_hi,
                    vget_low_s16(q5sb_mins[1]),
                );
                bias_acc[tok][1] = vmlal_s16(
                    bias_acc[tok][1],
                    bsums_lo,
                    vget_high_s16(q5sb_mins[0]),
                );
                bias_acc[tok][1] = vmlal_s16(
                    bias_acc[tok][1],
                    bsums_hi,
                    vget_high_s16(q5sb_mins[1]),
                );
            }
        }

        // Apply bias correction per token
        acc_f32[0][0] = vmlsq_f32(
            acc_f32[0][0],
            vcvtq_f32_s32(bias_acc[0][0]),
            sbd_min_0[0],
        );
        acc_f32[0][1] = vmlsq_f32(
            acc_f32[0][1],
            vcvtq_f32_s32(bias_acc[0][1]),
            sbd_min_1[0],
        );
        acc_f32[1][0] = vmlsq_f32(
            acc_f32[1][0],
            vcvtq_f32_s32(bias_acc[1][0]),
            sbd_min_0[1],
        );
        acc_f32[1][1] = vmlsq_f32(
            acc_f32[1][1],
            vcvtq_f32_s32(bias_acc[1][1]),
            sbd_min_1[1],
        );
        acc_f32[2][0] = vmlsq_f32(
            acc_f32[2][0],
            vcvtq_f32_s32(bias_acc[2][0]),
            sbd_min_0[2],
        );
        acc_f32[2][1] = vmlsq_f32(
            acc_f32[2][1],
            vcvtq_f32_s32(bias_acc[2][1]),
            sbd_min_1[2],
        );
        acc_f32[3][0] = vmlsq_f32(
            acc_f32[3][0],
            vcvtq_f32_s32(bias_acc[3][0]),
            sbd_min_0[3],
        );
        acc_f32[3][1] = vmlsq_f32(
            acc_f32[3][1],
            vcvtq_f32_s32(bias_acc[3][1]),
            sbd_min_1[3],
        );
    }

    // Store results
    for tok in 0..4 {
        let out_row = row_start + tok;
        let offset = out_row * params.out_features + col_start;
        vst1q_f32(params.output_ptr.add(offset), acc_f32[tok][0]);
        vst1q_f32(params.output_ptr.add(offset + 4), acc_f32[tok][1]);
    }
}

/// Q5_K GEMM kernel - parallelized with task stealing
/// Each task processes one token group (4 tokens) for one column group (8 columns)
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
    assert!(n_threads > 0, "n_threads must be > 0");

    let nb = in_features / QK_K;
    let n_row_groups = n_tokens / 4;
    let n_col_groups = out_features / 8;

    // Use coarser chunking: similar to reference's chunk_size strategy
    let total_work = n_row_groups * n_col_groups;
    let target_chunks = n_threads * 4;
    let chunk_size = if total_work <= target_chunks {
        1
    } else {
        (total_work + target_chunks - 1) / target_chunks
    };
    let n_chunks = (total_work + chunk_size - 1) / chunk_size;

    let params = WorkParamsQ5K_8x4 {
        weight_ptr: weight.as_ptr(),
        input_ptr: input.as_ptr(),
        output_ptr: output.as_mut_ptr(),
        nb,
        out_features,
        n_tokens,
        chunk_size,
        n_col_groups,
    };

    crate::backend::thread_pool::parallel_stealing_raw(
        n_chunks,
        n_threads,
        gemm_q5_k_8x4_work_fn_chunked,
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

// ============================================================================
// Q4_K Interleaved GEMM - follows reference's ggml_gemv_q4_K_8x4_q8_K
// ============================================================================

/// Work parameters for Q4_K interleaved GEMM
#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct WorkParamsQ4K {
    weight_ptr: *const BlockQ4_Kx8,
    input_ptr: *const BlockQ8_Kx4,
    output_ptr: *mut f32,
    nb: usize,
    out_features: usize,
    n_tokens: usize,
    chunk_size: usize,
    n_token_groups: usize,
}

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
        // BlockQ8_Kx4 bsums layout: bsums[row * 16 + group]
        // Each token has 16 bsums (one per 16-element group)
        // We need to merge them into 8 bsums (one per 32-element group) using pairwise add
        let mut bsums_arr: [[i16; 8]; Q8_K_BLOCKLEN] = [[0; 8]; Q8_K_BLOCKLEN];
        for row in 0..Q8_K_BLOCKLEN {
            // Load this token's 16 bsums
            let bsums_lo = vld1q_s16(q8.bsums.as_ptr().add(row * 16));
            let bsums_hi = vld1q_s16(q8.bsums.as_ptr().add(row * 16 + 8));
            // Pairwise add to merge 16 -> 8 bsums
            let merged = vpaddq_s16(bsums_lo, bsums_hi);
            vst1q_s16(bsums_arr[row].as_mut_ptr(), merged);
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

/// Chunked work function for Q4_K - processes multiple (row_group, token_group) pairs per task
#[cfg(target_arch = "aarch64")]
unsafe fn gemm_q4_k_work_fn_chunked(
    task_idx: usize,
    _tid: usize,
    data: *const u8,
) {
    let params = &*(data as *const WorkParamsQ4K);

    let n_col_groups = params.out_features / 8;
    let total_work = params.n_token_groups * n_col_groups;
    let start = task_idx * params.chunk_size;
    let end = (start + params.chunk_size).min(total_work);

    for work_idx in start..end {
        // Match original gemm_q4_k_work_fn: task_idx = row_group * n_token_groups + token_group
        // But we need to be consistent with the naming: token_group is rows, row_group is cols
        let token_group = work_idx % params.n_token_groups;
        let col_group = work_idx / params.n_token_groups;

        let weight_ptr = params.weight_ptr.add(col_group * params.nb);
        let input_ptr = params.input_ptr.add(token_group * params.nb);

        let row_start = token_group * 4;
        let col_start = col_group * 8;

        let m4b = vdupq_n_u8(0x0f);

        const Q8_K_BLOCKLEN: usize = 4;
        const ACC_SIZE: usize = Q8_K_BLOCKLEN * 2;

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

            let mut bsums_arr: [[i16; 8]; Q8_K_BLOCKLEN] =
                [[0; 8]; Q8_K_BLOCKLEN];
            for row in 0..Q8_K_BLOCKLEN {
                let bsums_lo = vld1q_s16(q8.bsums.as_ptr().add(row * 16));
                let bsums_hi = vld1q_s16(q8.bsums.as_ptr().add(row * 16 + 8));
                let merged = vpaddq_s16(bsums_lo, bsums_hi);
                vst1q_s16(bsums_arr[row].as_mut_ptr(), merged);
            }

            let mut bias_acc: [int32x4_t; ACC_SIZE] =
                [vdupq_n_s32(0); ACC_SIZE];

            for sb in 0..4 {
                let mut acc_lo: [int32x4_t; ACC_SIZE] =
                    [vdupq_n_s32(0); ACC_SIZE];
                let mut acc_hi: [int32x4_t; ACC_SIZE] =
                    [vdupq_n_s32(0); ACC_SIZE];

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

                for k in 0..8 {
                    let q8_blk0 =
                        vld1q_s8(q8.qs.as_ptr().add(sb * 256 + 16 * k));
                    let q8_blk1 =
                        vld1q_s8(q8.qs.as_ptr().add(sb * 256 + 16 * k + 128));

                    let q4_0123 =
                        vld1q_u8(q4.qs.as_ptr().add(sb * QK_K + 32 * k));
                    let q4_4567 =
                        vld1q_u8(q4.qs.as_ptr().add(sb * QK_K + 32 * k + 16));

                    let q4_0123_lo =
                        vreinterpretq_s8_u8(vandq_u8(q4_0123, m4b));
                    let q4_0123_hi =
                        vreinterpretq_s8_u8(vshrq_n_u8(q4_0123, 4));
                    let q4_4567_lo =
                        vreinterpretq_s8_u8(vandq_u8(q4_4567, m4b));
                    let q4_4567_hi =
                        vreinterpretq_s8_u8(vshrq_n_u8(q4_4567, 4));

                    acc_lo[0] =
                        vdotq_laneq_s32(acc_lo[0], q4_0123_lo, q8_blk0, 0);
                    acc_hi[0] =
                        vdotq_laneq_s32(acc_hi[0], q4_0123_hi, q8_blk1, 0);
                    acc_lo[1] =
                        vdotq_laneq_s32(acc_lo[1], q4_4567_lo, q8_blk0, 0);
                    acc_hi[1] =
                        vdotq_laneq_s32(acc_hi[1], q4_4567_hi, q8_blk1, 0);

                    acc_lo[2] =
                        vdotq_laneq_s32(acc_lo[2], q4_0123_lo, q8_blk0, 1);
                    acc_hi[2] =
                        vdotq_laneq_s32(acc_hi[2], q4_0123_hi, q8_blk1, 1);
                    acc_lo[3] =
                        vdotq_laneq_s32(acc_lo[3], q4_4567_lo, q8_blk0, 1);
                    acc_hi[3] =
                        vdotq_laneq_s32(acc_hi[3], q4_4567_hi, q8_blk1, 1);

                    acc_lo[4] =
                        vdotq_laneq_s32(acc_lo[4], q4_0123_lo, q8_blk0, 2);
                    acc_hi[4] =
                        vdotq_laneq_s32(acc_hi[4], q4_0123_hi, q8_blk1, 2);
                    acc_lo[5] =
                        vdotq_laneq_s32(acc_lo[5], q4_4567_lo, q8_blk0, 2);
                    acc_hi[5] =
                        vdotq_laneq_s32(acc_hi[5], q4_4567_hi, q8_blk1, 2);

                    acc_lo[6] =
                        vdotq_laneq_s32(acc_lo[6], q4_0123_lo, q8_blk0, 3);
                    acc_hi[6] =
                        vdotq_laneq_s32(acc_hi[6], q4_0123_hi, q8_blk1, 3);
                    acc_lo[7] =
                        vdotq_laneq_s32(acc_lo[7], q4_4567_lo, q8_blk0, 3);
                    acc_hi[7] =
                        vdotq_laneq_s32(acc_hi[7], q4_4567_hi, q8_blk1, 3);
                }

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
                    acc_f32[2 * row] = vfmaq_f32(
                        acc_f32[2 * row],
                        sbd_scale_0123[row],
                        sumf_0123,
                    );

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

    // Use coarser chunking: similar to reference's chunk_size strategy
    // Goal: ~n_threads * 4 chunks total, not fine-grained per-row/per-token tasks
    let total_work = n_row_groups * n_token_groups;
    let target_chunks = n_threads * 4;
    let chunk_size = if total_work <= target_chunks {
        1
    } else {
        (total_work + target_chunks - 1) / target_chunks
    };
    let n_chunks = (total_work + chunk_size - 1) / chunk_size;

    let params = WorkParamsQ4K {
        weight_ptr: weight.as_ptr(),
        input_ptr: input.as_ptr(),
        output_ptr: output.as_mut_ptr(),
        nb,
        out_features,
        n_tokens,
        chunk_size,
        n_token_groups,
    };

    crate::backend::thread_pool::parallel_stealing_raw(
        n_chunks,
        n_threads,
        gemm_q4_k_work_fn_chunked,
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

/// Work parameters for Q6_K interleaved GEMM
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

    // Based on reference's ggml_gemm_q6_K_8x4_q8_K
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
// IQ4_XS Interleaved GEMM (prefill path) - DISABLED
// BlockIQ4XSx8 type not available, use standard GEMM instead
// ============================================================================

/// Non-linear quantization lookup table for IQ4 formats
#[cfg(target_arch = "aarch64")]
const KVALUES_IQ4NL_I8: [i8; 16] =
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/*
/// Work parameters for IQ4_XS interleaved GEMM
#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct WorkParamsIQ4XS {
    weight_ptr: *const BlockIQ4XSx8,
    input_ptr: *const BlockQ8_Kx4,
    output_ptr: *mut f32,
    nb: usize,
    out_features: usize,
    n_tokens: usize,
}

/// Work function for IQ4_XS interleaved GEMM
/// SIMD-optimized following reference's pattern
///
/// Key insight from reference:
/// - vdotq_laneq_s32(acc, w, a, lane) broadcasts a's bytes [lane*4, lane*4+3]
/// - For Q8_Kx4 layout where bytes 0-3 = token 0's elements, lane 0 gives token 0's contribution
/// - We need separate weight vectors for each column, then accumulate per token
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn gemm_iq4_xs_work_fn(task_idx: usize, _tid: usize, data: *const u8) {
    let params = &*(data as *const WorkParamsIQ4XS);

    let n_token_groups = params.n_tokens / 4;
    let row_group = task_idx / n_token_groups;
    let token_group = task_idx % n_token_groups;

    let weight_ptr = params.weight_ptr.add(row_group * params.nb);
    let input_ptr = params.input_ptr.add(token_group * params.nb);

    let row_start = token_group * 4;
    let col_start = row_group * 8;

    let m4b = vdupq_n_u8(0x0F);
    let values = vld1q_s8(KVALUES_IQ4NL_I8.as_ptr());

    // Accumulators for 4 tokens x 8 columns
    let mut acc: [[f32; 8]; 4] = [[0.0; 8]; 4];

    for b in 0..params.nb {
        let q4 = &*weight_ptr.add(b);
        let q8 = &*input_ptr.add(b);

        // Load scales for all 8 columns
        let d_arr: [f32; 8] = [
            fp16_to_fp32(q4.d[0]),
            fp16_to_fp32(q4.d[1]),
            fp16_to_fp32(q4.d[2]),
            fp16_to_fp32(q4.d[3]),
            fp16_to_fp32(q4.d[4]),
            fp16_to_fp32(q4.d[5]),
            fp16_to_fp32(q4.d[6]),
            fp16_to_fp32(q4.d[7]),
        ];

        // Load Q8 scales (4 tokens) - already f32 in BlockQ8_Kx4
        let q8_d: [f32; 4] = [q8.d[0], q8.d[1], q8.d[2], q8.d[3]];

        // Process each sub-block (8 sub-blocks of 32 elements each)
        for ib in 0..8 {
            // Compute per-column scales for this sub-block
            let mut ls: [i32; 8] = [0; 8];
            for col in 0..8 {
                let scales_l_byte = q4.scales_l[col * 4 + ib / 2];
                let scales_l_shift = 4 * (ib % 2);
                let scales_l_bits = (scales_l_byte >> scales_l_shift) & 0x0F;
                let scales_h_bits = (q4.scales_h[col] >> (2 * ib)) & 0x03;
                ls[col] =
                    (scales_l_bits as i32 | (scales_h_bits as i32) << 4) - 32;
            }

            // Load scales as f32
            let ls_f32: [f32; 8] = [
                ls[0] as f32,
                ls[1] as f32,
                ls[2] as f32,
                ls[3] as f32,
                ls[4] as f32,
                ls[5] as f32,
                ls[6] as f32,
                ls[7] as f32,
            ];

            // Q8 offset for this sub-block: 32 elements * 4 tokens = 128 bytes
            let q8_offset = ib * 128;

            // Process 4 chunks (each chunk = 4 elements per token)
            for chunk in 0..4 {
                // Load Q8 for low nibble elements (16 bytes = 4 tokens' 4 elements)
                let a0 = vld1q_s8(q8.qs.as_ptr().add(q8_offset + chunk * 16));
                // Load Q8 for high nibble elements (offset by 64 bytes)
                let a1 =
                    vld1q_s8(q8.qs.as_ptr().add(q8_offset + 64 + chunk * 16));

                // Process each column
                for col in 0..8 {
                    // Load Q4 weight for this column and sub-block
                    let q4_offset = col * 128 + ib * 16;
                    let q4bits = vld1q_u8(q4.qs.as_ptr().add(q4_offset));

                    // Extract column's 4 bytes for this chunk and replicate for TBL
                    // Q4 layout: qs[k*16 + j*4 + i] for k=chunk, j=col-in-block(0), i=0..3
                    // So for chunk, the 4 bytes are at positions chunk*4 to chunk*4+3
                    let col_idx = vld1q_u8(
                        [
                            (chunk * 4) as u8,
                            (chunk * 4 + 1) as u8,
                            (chunk * 4 + 2) as u8,
                            (chunk * 4 + 3) as u8,
                            (chunk * 4) as u8,
                            (chunk * 4 + 1) as u8,
                            (chunk * 4 + 2) as u8,
                            (chunk * 4 + 3) as u8,
                            (chunk * 4) as u8,
                            (chunk * 4 + 1) as u8,
                            (chunk * 4 + 2) as u8,
                            (chunk * 4 + 3) as u8,
                            (chunk * 4) as u8,
                            (chunk * 4 + 1) as u8,
                            (chunk * 4 + 2) as u8,
                            (chunk * 4 + 3) as u8,
                        ]
                        .as_ptr(),
                    );

                    let w_bytes = vqtbl1q_u8(q4bits, col_idx);

                    // Lookup LOW nibbles in KVALUES
                    let w_lo = vqtbl1q_s8(values, vandq_u8(w_bytes, m4b));

                    // Lookup HIGH nibbles in KVALUES
                    let w_hi = vqtbl1q_s8(values, vshrq_n_u8(w_bytes, 4));

                    // Compute dot products using vdotq_laneq_s32
                    // lane 0 = token 0 (bytes 0-3 of a0), lane 1 = token 1, etc.
                    let vzero = vdupq_n_s32(0);

                    let dot_lo_0 = vdotq_laneq_s32(vzero, w_lo, a0, 0);
                    let dot_lo_1 = vdotq_laneq_s32(vzero, w_lo, a0, 1);
                    let dot_lo_2 = vdotq_laneq_s32(vzero, w_lo, a0, 2);
                    let dot_lo_3 = vdotq_laneq_s32(vzero, w_lo, a0, 3);

                    let dot_hi_0 = vdotq_laneq_s32(vzero, w_hi, a1, 0);
                    let dot_hi_1 = vdotq_laneq_s32(vzero, w_hi, a1, 1);
                    let dot_hi_2 = vdotq_laneq_s32(vzero, w_hi, a1, 2);
                    let dot_hi_3 = vdotq_laneq_s32(vzero, w_hi, a1, 3);

                    // Combine results - each lane gives one token's contribution
                    // lane 0 = token 0, lane 1 = token 1, etc.
                    let sum0 = vgetq_lane_s32(dot_lo_0, 0)
                        + vgetq_lane_s32(dot_hi_0, 0);
                    let sum1 = vgetq_lane_s32(dot_lo_1, 1)
                        + vgetq_lane_s32(dot_hi_1, 1);
                    let sum2 = vgetq_lane_s32(dot_lo_2, 2)
                        + vgetq_lane_s32(dot_hi_2, 2);
                    let sum3 = vgetq_lane_s32(dot_lo_3, 3)
                        + vgetq_lane_s32(dot_hi_3, 3);

                    acc[0][col] +=
                        d_arr[col] * q8_d[0] * sum0 as f32 * ls_f32[col];
                    acc[1][col] +=
                        d_arr[col] * q8_d[1] * sum1 as f32 * ls_f32[col];
                    acc[2][col] +=
                        d_arr[col] * q8_d[2] * sum2 as f32 * ls_f32[col];
                    acc[3][col] +=
                        d_arr[col] * q8_d[3] * sum3 as f32 * ls_f32[col];
                }
            }
        }
    }

    // Store results
    for token in 0..4 {
        let out_row = row_start + token;
        for col in 0..8 {
            let out_col = col_start + col;
            let offset = out_row * params.out_features + out_col;
            *params.output_ptr.add(offset) = acc[token][col];
        }
    }
}
*/

// ============================================================================
// Interleaved Input Quantization (4 rows -> BlockQ8_Kx4)
// ============================================================================

/// Quantize 4 rows of float32 data into interleaved BlockQ8_Kx4 format
/// Layout matches reference's ggml_quantize_mat_q8_K_4x4_generic
///
/// Interleaving pattern (blck_size_interleave = 4):
/// qs[0..3]   = row0[0..3]
/// qs[4..7]   = row1[0..3]
/// qs[8..11]  = row2[0..3]
/// qs[12..15] = row3[0..3]
/// qs[16..19] = row0[4..7]
/// etc.
///
/// Each 16-byte chunk contains 4 bytes from each of 4 rows
/// This allows vdotq_laneq_s32 to compute dot products for all 4 rows
/// by extracting the appropriate 4-byte lane.
pub fn quantize_rows_to_q8_kx4(rows: [&[f32]; 4], output: &mut [BlockQ8_Kx4]) {
    let n = rows[0].len();
    assert!(n % QK_K == 0, "Input size must be multiple of QK_K");
    assert!(rows[1].len() == n && rows[2].len() == n && rows[3].len() == n);

    let nb = n / QK_K;
    assert!(output.len() >= nb, "Output buffer too small");

    for i in 0..nb {
        let block = &mut output[i];
        let block_offset = i * QK_K;

        // Find max absolute value for each row and compute scale
        let mut iscale: [f32; 4] = [0.0; 4];
        for row_idx in 0..4 {
            let mut amax: f32 = 0.0;
            let mut max_val: f32 = 0.0;
            for j in 0..QK_K {
                let val = rows[row_idx][block_offset + j];
                if val.abs() > amax {
                    amax = val.abs();
                    max_val = val;
                }
            }

            iscale[row_idx] = if amax != 0.0 { -127.0 / max_val } else { 0.0 };
            block.d[row_idx] =
                if amax != 0.0 { 1.0 / iscale[row_idx] } else { 0.0 };
        }

        // Interleave quantized values
        // Pattern from reference:
        // src_id = (j % 16) / 4  (which row: 0-3)
        // src_offset = (j / 16) * 4 + (j % 4)  (position within that row)
        for j in 0..(QK_K * 4) {
            let src_id = (j % 16) / 4;
            let src_offset = (j / 16) * 4 + (j % 4);
            let val = rows[src_id][block_offset + src_offset];
            // Use MIN(127, v) like reference
            let v = (val * iscale[src_id]).round() as i32;
            block.qs[j] = v.min(127) as i8;
        }

        // Compute bsums (sum of quants in groups of 16)
        // bsums layout: bsums[row * 16 + group] for 4 rows x 16 groups
        // Each row has 16 groups of 16 elements each (256 total)
        // bsums[0..15] = row 0's 16 bsums
        // bsums[16..31] = row 1's 16 bsums
        // bsums[32..47] = row 2's 16 bsums
        // bsums[48..63] = row 3's 16 bsums
        for j in 0..64 {
            block.bsums[j] = 0;
        }

        for j in 0..(QK_K * 4) {
            let src_id = (j % 16) / 4; // which row (0-3)
            let src_offset = (j / 16) * 4 + (j % 4); // position in that row (0-255)
            let group_in_row = src_offset / 16; // which 16-element group (0-15)
            let index = src_id * 16 + group_in_row;
            block.bsums[index] += block.qs[j] as i16;
        }
    }
}

// ============================================================================
// IQ4_XS Interleaved GEMM (prefill path) - DISABLED
// BlockIQ4XSx8 type not available, use standard GEMM instead
// ============================================================================

/*
/// Interleaved GEMM for IQ4_XS weights with BlockQ8_Kx4 input (prefill path)
/// Processes 4 tokens x 8 columns at once for cache efficiency
#[cfg(target_arch = "aarch64")]
pub unsafe fn gemm_iq4_xs_x8_q8_k_x4(
    weight: &[BlockIQ4XSx8],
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

    let params = WorkParamsIQ4XS {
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
        gemm_iq4_xs_work_fn,
        &params as *const _ as *const u8,
    );
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemm_iq4_xs_x8_q8_k_x4(
    _weight: &[BlockIQ4XSx8],
    _input: &[BlockQ8_Kx4],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
    _n_tokens: usize,
    _n_threads: usize,
) {
    unimplemented!("Interleaved GEMM requires aarch64 with DOTPROD");
}
*/

// ============================================================================
// IQ4_NL Interleaved GEMM (prefill path, uses Q8_0 input)
// ============================================================================

const QK4_0: usize = 32;

/// Work parameters for IQ4_NL interleaved GEMM
#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct WorkParamsIQ4NL {
    weight_ptr: *const BlockIQ4NLx8,
    input_ptr: *const BlockQ8_0x4,
    output_ptr: *mut f32,
    nb: usize,
    out_features: usize,
    n_tokens: usize,
}

/// Work function for IQ4_NL interleaved GEMM
#[cfg(target_arch = "aarch64")]
unsafe fn gemm_iq4_nl_work_fn(task_idx: usize, _tid: usize, data: *const u8) {
    let params = &*(data as *const WorkParamsIQ4NL);

    let n_token_groups = params.n_tokens / 4;
    let row_group = task_idx / n_token_groups;
    let token_group = task_idx % n_token_groups;

    let weight_ptr = params.weight_ptr.add(row_group * params.nb);
    let input_ptr = params.input_ptr.add(token_group * params.nb);

    let row_start = token_group * 4;
    let col_start = row_group * 8;

    let m4b = vdupq_n_u8(0x0f);
    let vzero = vdupq_n_s32(0);
    let values = vld1q_s8(KVALUES_IQ4NL_I8.as_ptr());

    // Accumulators for 4 tokens x 8 columns
    let mut acc: [[f32; 8]; 4] = [[0.0; 8]; 4];

    for b in 0..params.nb {
        let q4 = &*weight_ptr.add(b);
        let q8 = &*input_ptr.add(b);

        // Load scales for all 8 columns
        let d_arr: [f32; 8] = [
            fp16_to_fp32(q4.d[0]),
            fp16_to_fp32(q4.d[1]),
            fp16_to_fp32(q4.d[2]),
            fp16_to_fp32(q4.d[3]),
            fp16_to_fp32(q4.d[4]),
            fp16_to_fp32(q4.d[5]),
            fp16_to_fp32(q4.d[6]),
            fp16_to_fp32(q4.d[7]),
        ];

        // Load q8 scales for 4 tokens
        let q8_d: [f32; 4] = [
            fp16_to_fp32(q8.d[0]),
            fp16_to_fp32(q8.d[1]),
            fp16_to_fp32(q8.d[2]),
            fp16_to_fp32(q8.d[3]),
        ];

        // Process interleaved q8 data (4 rows x 32 values)
        for k in 0..2 {
            // Load 16 bytes of q8 (4 rows x 4 values each, interleaved)
            let q8_chunk = vld1q_s8(q8.qs.as_ptr().add(k * 16));

            for col in 0..8 {
                // Load q4 bits for this column
                let q4bits = vld1q_u8(q4.qs.as_ptr().add(col * 16 + k * 8));

                let q4b_lo = vqtbl1q_s8(values, vandq_u8(q4bits, m4b));
                let q4b_hi = vqtbl1q_s8(values, vshrq_n_u8(q4bits, 4));

                // Compute dot product for each of 4 rows (unrolled)
                let q8_row0 = vdupq_laneq_s8(q8_chunk, 0);
                let prod0 = vdotq_s32(
                    vdotq_s32(vzero, q4b_lo, q8_row0),
                    q4b_hi,
                    q8_row0,
                );
                acc[0][col] += d_arr[col] * q8_d[0] * vaddvq_s32(prod0) as f32;

                let q8_row1 = vdupq_laneq_s8(q8_chunk, 1);
                let prod1 = vdotq_s32(
                    vdotq_s32(vzero, q4b_lo, q8_row1),
                    q4b_hi,
                    q8_row1,
                );
                acc[1][col] += d_arr[col] * q8_d[1] * vaddvq_s32(prod1) as f32;

                let q8_row2 = vdupq_laneq_s8(q8_chunk, 2);
                let prod2 = vdotq_s32(
                    vdotq_s32(vzero, q4b_lo, q8_row2),
                    q4b_hi,
                    q8_row2,
                );
                acc[2][col] += d_arr[col] * q8_d[2] * vaddvq_s32(prod2) as f32;

                let q8_row3 = vdupq_laneq_s8(q8_chunk, 3);
                let prod3 = vdotq_s32(
                    vdotq_s32(vzero, q4b_lo, q8_row3),
                    q4b_hi,
                    q8_row3,
                );
                acc[3][col] += d_arr[col] * q8_d[3] * vaddvq_s32(prod3) as f32;
            }
        }
    }

    // Store results
    for token in 0..4 {
        let out_row = row_start + token;
        for col in 0..8 {
            let out_col = col_start + col;
            let offset = out_row * params.out_features + out_col;
            *params.output_ptr.add(offset) = acc[token][col];
        }
    }
}

/// Interleaved GEMM for IQ4_NL weights with BlockQ8_0x4 input (prefill path)
/// Processes 4 tokens x 8 columns at once for cache efficiency
#[cfg(target_arch = "aarch64")]
pub unsafe fn gemm_iq4_nl_x8_q8_0_x4(
    weight: &[BlockIQ4NLx8],
    input: &[BlockQ8_0x4],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_tokens: usize,
    n_threads: usize,
) {
    assert!(out_features % 8 == 0, "out_features must be multiple of 8");
    assert!(in_features % QK4_0 == 0, "in_features must be multiple of QK4_0");
    assert!(n_tokens % 4 == 0, "n_tokens must be multiple of 4");

    let nb = in_features / QK4_0;
    let n_row_groups = out_features / 8;
    let n_token_groups = n_tokens / 4;

    let params = WorkParamsIQ4NL {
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
        gemm_iq4_nl_work_fn,
        &params as *const _ as *const u8,
    );
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemm_iq4_nl_x8_q8_0_x4(
    _weight: &[BlockIQ4NLx8],
    _input: &[BlockQ8_0x4],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
    _n_tokens: usize,
    _n_threads: usize,
) {
    unimplemented!("Interleaved GEMM requires aarch64 with DOTPROD");
}

// ============================================================================
// Q4_0 Interleaved GEMM
// ============================================================================

#[cfg(target_arch = "aarch64")]
use crate::types::{BlockQ4_0x4, BlockQ4_0x8};

/// Work parameters for Q4_0 interleaved GEMM
#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct WorkParamsQ4_0 {
    weight_ptr: *const BlockQ4_0x4,
    input_ptr: *const BlockQ8_0x4,
    output_ptr: *mut f32,
    nb: usize,
    out_features: usize,
    n_tokens: usize,
}

/// Q4_0 work function - process one token group (4 tokens) for one row group (4 columns)
/// SIMD-optimized using NEON DOT and TBL
///
/// Layout (following reference ggml_gemm_q4_0_4x4_q8_0_generic):
/// - Q4_0 format: byte j has element j in low nibble, element j+16 in high nibble
/// - Q4_0x4 with blocklen=4: qs[k * 16 + j * 4 + i] for k=0..3, j=0..3 (column), i=0..3
/// - Q8_0x4 with blck_size_interleave=4:
///   Low nibble: qs[k * 16 + m * 4 + i] for elements 4k+i
///   High nibble: qs[k * 16 + m * 4 + i + 64] for elements 16+4k+i
///
/// Q4_0 dequantization (XOR 0x88 already applied during repack):
/// - Low nibble: ((q4_byte & 0x0F) << 4) as i8 (sign-extend)
/// - High nibble: (q4_byte & 0xF0) as i8 (already signed)
/// - Result needs to be divided by 16 (right shift 4)
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn gemm_q4_0_work_fn(task_idx: usize, _tid: usize, data: *const u8) {
    let params = &*(data as *const WorkParamsQ4_0);

    let n_token_groups = params.n_tokens / 4;
    let row_group = task_idx / n_token_groups;
    let token_group = task_idx % n_token_groups;

    let weight_ptr = params.weight_ptr.add(row_group * params.nb);
    let input_ptr = params.input_ptr.add(token_group * params.nb);

    let row_start = token_group * 4;
    let col_start = row_group * 4;

    // Accumulators for 4 tokens x 4 columns
    let mut sumf: [[f32; 4]; 4] = [[0.0; 4]; 4];

    let vzero = vdupq_n_s32(0);
    let m4b = vdupq_n_u8(0x0F);

    for b in 0..params.nb {
        let q4 = &*weight_ptr.add(b);
        let q8 = &*input_ptr.add(b);

        // Load Q4 scales (4 columns)
        let d4: [f32; 4] = [
            fp16_to_fp32(q4.d[0]),
            fp16_to_fp32(q4.d[1]),
            fp16_to_fp32(q4.d[2]),
            fp16_to_fp32(q4.d[3]),
        ];

        // Load Q8 scales (4 tokens)
        let q8_d: [f32; 4] = [
            fp16_to_fp32(q8.d[0]),
            fp16_to_fp32(q8.d[1]),
            fp16_to_fp32(q8.d[2]),
            fp16_to_fp32(q8.d[3]),
        ];

        // Process chunks k=0..3 (each chunk = 4 elements per token)
        for k in 0..4 {
            // Load 16 bytes of weight for this chunk
            let w_chunk = vld1q_u8(q4.qs.as_ptr().add(k * 16));

            // Load 16 bytes of input for elements 4k..4k+3 (low nibble)
            let i_low = vld1q_s8(q8.qs.as_ptr().add(k * 16));

            // Load 16 bytes of input for elements 16+4k..16+4k+3 (high nibble)
            let i_high = vld1q_s8(q8.qs.as_ptr().add(k * 16 + 64));

            // Process each column
            for j in 0..4 {
                // TBL index to extract column j's 4 bytes and repeat for each token
                let col_idx = vld1q_u8(
                    [
                        (j * 4) as u8,
                        (j * 4 + 1) as u8,
                        (j * 4 + 2) as u8,
                        (j * 4 + 3) as u8,
                        (j * 4) as u8,
                        (j * 4 + 1) as u8,
                        (j * 4 + 2) as u8,
                        (j * 4 + 3) as u8,
                        (j * 4) as u8,
                        (j * 4 + 1) as u8,
                        (j * 4 + 2) as u8,
                        (j * 4 + 3) as u8,
                        (j * 4) as u8,
                        (j * 4 + 1) as u8,
                        (j * 4 + 2) as u8,
                        (j * 4 + 3) as u8,
                    ]
                    .as_ptr(),
                );

                // Extract column j's weight bytes
                let w_col = vqtbl1q_u8(w_chunk, col_idx);

                // Dequantize low nibbles: ((w_col & 0x0F) << 4) as i8
                let w_lo_nibble = vandq_u8(w_col, m4b);
                let w_lo = vshlq_n_s8(vreinterpretq_s8_u8(w_lo_nibble), 4);

                // Dequantize high nibbles: (w_col & 0xF0) as i8 (already signed after XOR 0x88)
                let w_hi_nibble = vandq_u8(w_col, vshlq_n_u8(m4b, 4)); // 0xF0
                let w_hi = vreinterpretq_s8_u8(w_hi_nibble);

                // Dot products
                let dot_lo = vdotq_s32(vzero, w_lo, i_low);
                let dot_hi = vdotq_s32(vzero, w_hi, i_high);

                // Combine and divide by 16 (right shift 4)
                let dot_total = vaddq_s32(dot_lo, dot_hi);
                let dot_shifted = vshrq_n_s32(dot_total, 4);

                // Extract results
                let results = [
                    vgetq_lane_s32(dot_shifted, 0),
                    vgetq_lane_s32(dot_shifted, 1),
                    vgetq_lane_s32(dot_shifted, 2),
                    vgetq_lane_s32(dot_shifted, 3),
                ];

                for m in 0..4 {
                    sumf[m][j] += results[m] as f32 * q8_d[m] * d4[j];
                }
            }
        }
    }

    // Store results
    for m in 0..4 {
        for j in 0..4 {
            let out_row = row_start + m;
            let offset = out_row * params.out_features + col_start + j;
            *params.output_ptr.add(offset) = sumf[m][j];
        }
    }
}

/// Q4_0 interleaved GEMM (4 columns x 4 tokens)
#[cfg(target_arch = "aarch64")]
pub unsafe fn gemm_q4_0_4x4_q8_0(
    weight: &[BlockQ4_0x4],
    input: &[BlockQ8_0x4],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_tokens: usize,
    n_threads: usize,
) {
    assert!(out_features % 4 == 0, "out_features must be multiple of 4");
    assert!(in_features % 32 == 0, "in_features must be multiple of 32");
    assert!(n_tokens % 4 == 0, "n_tokens must be multiple of 4");

    let nb = in_features / 32;
    let n_row_groups = out_features / 4;
    let n_token_groups = n_tokens / 4;

    let params = WorkParamsQ4_0 {
        weight_ptr: weight.as_ptr(),
        input_ptr: input.as_ptr(),
        output_ptr: output.as_mut_ptr(),
        nb,
        out_features,
        n_tokens,
    };

    // Execute tasks
    let n_tasks = n_row_groups * n_token_groups;
    for task_idx in 0..n_tasks {
        gemm_q4_0_work_fn(task_idx, 0, &params as *const _ as *const u8);
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub unsafe fn gemm_q4_0_4x4_q8_0(
    _weight: &[BlockQ4_0x4],
    _input: &[BlockQ8_0x4],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
    _n_tokens: usize,
    _n_threads: usize,
) {
    unimplemented!("Interleaved GEMM requires aarch64 with DOTPROD");
}

// ============================================================================
// Q4_0 8x8 Interleaved GEMM (8 columns)
// ============================================================================

/// Work parameters for Q4_0 8x8 interleaved GEMM
#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct WorkParamsQ4_0_8x8 {
    weight_ptr: *const BlockQ4_0x8,
    input_ptr: *const BlockQ8_0x4,
    output_ptr: *mut f32,
    nb: usize,
    out_features: usize,
    n_tokens: usize,
}

/// Q4_0 8x8 work function - process one token group (4 tokens) for one row group (8 columns)
///
/// Layout (following reference ggml_gemm_q4_0_8x8_q8_0_generic):
/// - Q4_0x8: 8 columns interleaved, blocklen=8
///   qs[k * 64 + j * 8 + i] where k=0..1, j=0..7, i=0..7
/// - Q8_0x4: 4 tokens interleaved
///   Low nibble: qs[k * 32 + m * 8 + i] (first half)
///   High nibble: qs[k * 32 + m * 8 + i + 64] (second half)
#[cfg(target_arch = "aarch64")]
unsafe fn gemm_q4_0_8x8_work_fn(task_idx: usize, _tid: usize, data: *const u8) {
    let params = &*(data as *const WorkParamsQ4_0_8x8);

    let n_token_groups = params.n_tokens / 4;
    let row_group = task_idx / n_token_groups;
    let token_group = task_idx % n_token_groups;

    let weight_ptr = params.weight_ptr.add(row_group * params.nb);
    let input_ptr = params.input_ptr.add(token_group * params.nb);

    let row_start = token_group * 4;
    let col_start = row_group * 8;

    // Accumulators for 4 tokens x 8 columns
    let mut sumf: [[f32; 8]; 4] = [[0.0; 8]; 4];

    const QK8_0: usize = 32;
    const BLOCKLEN: usize = 8;

    for b in 0..params.nb {
        let q4 = &*weight_ptr.add(b);
        let q8 = &*input_ptr.add(b);

        // Load Q4 scales (8 columns)
        let d8: [f32; 8] = [
            fp16_to_fp32(q4.d[0]),
            fp16_to_fp32(q4.d[1]),
            fp16_to_fp32(q4.d[2]),
            fp16_to_fp32(q4.d[3]),
            fp16_to_fp32(q4.d[4]),
            fp16_to_fp32(q4.d[5]),
            fp16_to_fp32(q4.d[6]),
            fp16_to_fp32(q4.d[7]),
        ];

        // Load Q8 scales (4 tokens)
        let q8_d: [f32; 4] = [
            fp16_to_fp32(q8.d[0]),
            fp16_to_fp32(q8.d[1]),
            fp16_to_fp32(q8.d[2]),
            fp16_to_fp32(q8.d[3]),
        ];

        // Process chunks following reference pattern
        // Q4_0x8 with blocklen=8: end = QK4_0 * 4 / blocklen = 32 * 4 / 8 = 16
        // For each chunk k (0..1 for blocklen=8):
        //   Q4 chunk k contains bytes k*64 .. k*64+63
        //   Within each chunk: 8 bytes per column
        //
        // Actually for Q4_0x8 with blck_size_interleave=8:
        //   end = QK4_0 * 4 / 8 = 16
        //   For i=0..15:
        //     src_id = i % 8 (column)
        //     src_offset = (i / 8) * 8
        //     dst_offset = i * 8
        //
        // So layout is:
        //   dst 0..7: column 0's bytes 0..7
        //   dst 8..15: column 1's bytes 0..7
        //   ...
        //   dst 56..63: column 7's bytes 0..7
        //   dst 64..71: column 0's bytes 8..15
        //   ...
        //   dst 120..127: column 7's bytes 8..15

        for k in 0..(QK8_0 / (2 * BLOCKLEN)) {
            // Q4 chunk base offset
            let q4_chunk_base = k * 64;

            // Q8 chunk offsets
            // For blocklen=8: low nibble uses qs[k*32 + ...], high uses qs[k*32 + ... + 64]
            let q8_low_base = k * 32;
            let q8_high_base = k * 32 + 64;

            for m in 0..4 {
                // token
                for j in 0..8 {
                    // column
                    let mut sumi: i32 = 0;

                    // Each column has 8 bytes in the chunk
                    let col_offset = j * 8;

                    for i in 0..BLOCKLEN {
                        let q4_byte = q4.qs[q4_chunk_base + col_offset + i];

                        // Extract low and high nibbles
                        // XOR 0x88 already applied during repack to convert unsigned to signed
                        let v0 = ((q4_byte & 0x0F) << 4) as i8 as i32; // Low nibble, shifted
                        let v1 = (q4_byte & 0xF0) as i8 as i32; // High nibble

                        // Q8 elements for token m
                        // Low nibble uses first half of Q8 (elements 0..15)
                        // High nibble uses second half of Q8 (elements 16..31)
                        let q8_low =
                            q8.qs[q8_low_base + m * 8 + i] as i8 as i32;
                        let q8_high =
                            q8.qs[q8_high_base + m * 8 + i] as i8 as i32;

                        sumi += (v0 * q8_low + v1 * q8_high) >> 4;
                    }

                    // Apply scale and accumulate
                    let scale = q8_d[m] * d8[j];
                    sumf[m][j] += sumi as f32 * scale;
                }
            }
        }
    }

    // Store results
    for m in 0..4 {
        for j in 0..8 {
            let out_row = row_start + m;
            let offset = out_row * params.out_features + col_start + j;
            *params.output_ptr.add(offset) = sumf[m][j];
        }
    }
}

/// Q4_0 8x8 interleaved GEMM (8 columns x 4 tokens)
/// Uses BlockQ4_0x8 for weights (8 columns) and BlockQ8_0x4 for inputs (4 tokens)
#[cfg(target_arch = "aarch64")]
pub unsafe fn gemm_q4_0_8x8_q8_0(
    weight: &[BlockQ4_0x8],
    input: &[BlockQ8_0x4],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_tokens: usize,
    n_threads: usize,
) {
    assert!(out_features % 8 == 0, "out_features must be multiple of 8");
    assert!(in_features % 32 == 0, "in_features must be multiple of 32");
    assert!(n_tokens % 4 == 0, "n_tokens must be multiple of 4");

    let nb = in_features / 32;
    let n_row_groups = out_features / 8;
    let n_token_groups = n_tokens / 4;

    let params = WorkParamsQ4_0_8x8 {
        weight_ptr: weight.as_ptr(),
        input_ptr: input.as_ptr(),
        output_ptr: output.as_mut_ptr(),
        nb,
        out_features,
        n_tokens,
    };

    // Execute tasks
    let n_tasks = n_row_groups * n_token_groups;
    for task_idx in 0..n_tasks {
        gemm_q4_0_8x8_work_fn(task_idx, 0, &params as *const _ as *const u8);
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub unsafe fn gemm_q4_0_8x8_q8_0(
    _weight: &[BlockQ4_0x8],
    _input: &[BlockQ8_0x4],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
    _n_tokens: usize,
    _n_threads: usize,
) {
    unimplemented!("Interleaved GEMM requires aarch64 with DOTPROD");
}

// ============================================================================
// Q8_0 Interleaved GEMM
// ============================================================================

/// Interleaved GEMM for Q8_0x4 weights with Q8_0x4 input
/// Direct int8 x int8 matrix multiplication
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemm_q8_0_4x4_q8_0(
    weight: &[BlockQ8_0x4],
    input: &[BlockQ8_0x4],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_tokens: usize,
) {
    const QK: usize = 32;
    const NCOLS_INTERLEAVED: usize = 4;

    let nb = in_features / QK;
    assert!(
        out_features % NCOLS_INTERLEAVED == 0,
        "out_features must be multiple of 4"
    );
    assert!(n_tokens % 4 == 0, "n_tokens must be multiple of 4");
    assert!(nb > 0, "in_features must be multiple of 32");

    let n_row_groups = out_features / NCOLS_INTERLEAVED;
    let n_token_groups = n_tokens / 4;

    for y in 0..n_token_groups {
        for x in 0..n_row_groups {
            let w_ptr = weight.as_ptr().add(x * nb);
            let i_ptr = input.as_ptr().add(y * nb);

            let mut sumf = [vdupq_n_f32(0.0f32); 4];

            for l in 0..nb {
                let w = &*w_ptr.add(l);
                let i = &*i_ptr.add(l);

                // Load scales using fp16_to_fp32
                let w_d_arr: [f32; 4] = [
                    fp16_to_fp32(w.d[0]),
                    fp16_to_fp32(w.d[1]),
                    fp16_to_fp32(w.d[2]),
                    fp16_to_fp32(w.d[3]),
                ];
                let w_d = vld1q_f32(w_d_arr.as_ptr());
                let i_d_arr: [f32; 4] = [
                    fp16_to_fp32(i.d[0]),
                    fp16_to_fp32(i.d[1]),
                    fp16_to_fp32(i.d[2]),
                    fp16_to_fp32(i.d[3]),
                ];
                let i_d = vld1q_f32(i_d_arr.as_ptr());

                let mut sumi = [vdupq_n_s32(0); 4];

                // Process 128 bytes in 8 groups of 16 bytes
                for k_group in 0..8 {
                    // Each 16-byte vector has interleaved data for 4 rows/columns
                    let w_k = vld1q_s8(w.qs.as_ptr().add(k_group * 16));
                    let i_k = vld1q_s8(i.qs.as_ptr().add(k_group * 16));

                    // Use vdotq_laneq_s32 for dot product
                    sumi[0] = vdotq_laneq_s32(sumi[0], w_k, i_k, 0);
                    sumi[1] = vdotq_laneq_s32(sumi[1], w_k, i_k, 1);
                    sumi[2] = vdotq_laneq_s32(sumi[2], w_k, i_k, 2);
                    sumi[3] = vdotq_laneq_s32(sumi[3], w_k, i_k, 3);
                }

                // Accumulate with scales
                sumf[0] = vmlaq_f32(
                    sumf[0],
                    vmulq_laneq_f32(w_d, i_d, 0),
                    vcvtq_f32_s32(sumi[0]),
                );
                sumf[1] = vmlaq_f32(
                    sumf[1],
                    vmulq_laneq_f32(w_d, i_d, 1),
                    vcvtq_f32_s32(sumi[1]),
                );
                sumf[2] = vmlaq_f32(
                    sumf[2],
                    vmulq_laneq_f32(w_d, i_d, 2),
                    vcvtq_f32_s32(sumi[2]),
                );
                sumf[3] = vmlaq_f32(
                    sumf[3],
                    vmulq_laneq_f32(w_d, i_d, 3),
                    vcvtq_f32_s32(sumi[3]),
                );
            }

            // Store results
            vst1q_f32(
                output.as_mut_ptr().add((y * 4) * out_features + x * 4),
                sumf[0],
            );
            vst1q_f32(
                output.as_mut_ptr().add((y * 4 + 1) * out_features + x * 4),
                sumf[1],
            );
            vst1q_f32(
                output.as_mut_ptr().add((y * 4 + 2) * out_features + x * 4),
                sumf[2],
            );
            vst1q_f32(
                output.as_mut_ptr().add((y * 4 + 3) * out_features + x * 4),
                sumf[3],
            );
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub unsafe fn gemm_q8_0_4x4_q8_0(
    _weight: &[BlockQ8_0x4],
    _input: &[BlockQ8_0x4],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
    _n_tokens: usize,
) {
    unimplemented!("Interleaved GEMM requires aarch64 with DOTPROD");
}

// ============================================================================
// IQ4_NL_4x4 Interleaved GEMM
// ============================================================================

/// Interleaved GEMM for IQ4_NLx4 weights with Q8_0x4 input
/// Uses non-linear 4-bit quantization lookup table
/// SIMD-optimized using NEON DOT and TBL
///
/// IQ4_NL layout:
/// - Each byte encodes 2 values: low nibble for element j, high nibble for element j+16
/// - qs[j] low nibble -> element j, high nibble -> element j+16
///
/// IQ4_NLx4 layout (from repack_iq4_nl_to_x4):
/// - For each 16-byte chunk k (k=0..3):
///   - bytes 0-3: column 0's elements k*4..k*4+3
///   - bytes 4-7: column 1's elements k*4..k*4+3
///   - bytes 8-11: column 2's elements k*4..k*4+3
///   - bytes 12-15: column 3's elements k*4..k*4+3
///
/// Q8_0x4 layout:
/// - chunk 0-3 (qs[0..64]): tokens' elements 0-15
/// - chunk 4-7 (qs[64..128]): tokens' elements 16-31
/// - Each 16-byte chunk: bytes 0-3 = token 0 elements, 4-7 = token 1 elements, etc.
/// - This layout is DOT-friendly: each group of 4 bytes corresponds to one token
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemm_iq4_nl_4x4_q8_0(
    weight: &[BlockIQ4NLx4],
    input: &[BlockQ8_0x4],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_tokens: usize,
) {
    const QK8_0: usize = 32;

    let nb = in_features / QK8_0;
    assert!(out_features % 4 == 0, "out_features must be multiple of 4");
    assert!(n_tokens % 4 == 0, "n_tokens must be multiple of 4");
    assert!(nb > 0, "in_features must be multiple of 32");

    let n_row_groups = out_features / 4;
    let n_token_groups = n_tokens / 4;

    // Load KVALUES lookup table
    let values = vld1q_s8(KVALUES_IQ4NL_I8.as_ptr());
    let m4b = vdupq_n_u8(0x0F);
    let vzero = vdupq_n_s32(0);

    for y in 0..n_token_groups {
        for x in 0..n_row_groups {
            let w_ptr = weight.as_ptr().add(x * nb);
            let i_ptr = input.as_ptr().add(y * nb);

            // Accumulators for 4 tokens x 4 columns
            let mut sumf: [[f32; 4]; 4] = [[0.0; 4]; 4];

            for l in 0..nb {
                let w = &*w_ptr.add(l);
                let inp = &*i_ptr.add(l);

                // Load weight scales (4 columns)
                let w_d: [f32; 4] = [
                    fp16_to_fp32(w.d[0]),
                    fp16_to_fp32(w.d[1]),
                    fp16_to_fp32(w.d[2]),
                    fp16_to_fp32(w.d[3]),
                ];

                // Load input scales (4 tokens)
                let inp_d: [f32; 4] = [
                    fp16_to_fp32(inp.d[0]),
                    fp16_to_fp32(inp.d[1]),
                    fp16_to_fp32(inp.d[2]),
                    fp16_to_fp32(inp.d[3]),
                ];

                // Process elements 0-15 (low nibbles, input chunks 0-3)
                for k in 0..4 {
                    // Load 16 bytes of weight for this chunk
                    let w_chunk = vld1q_u8(w.qs.as_ptr().add(k * 16));

                    // Load 16 bytes of input for this chunk (no rearrangement needed!)
                    // Input layout is already DOT-friendly:
                    // bytes 0-3 = token 0, 4-7 = token 1, 8-11 = token 2, 12-15 = token 3
                    let i_chunk = vld1q_s8(inp.qs.as_ptr().add(k * 16));

                    // Process each column
                    for j in 0..4 {
                        // TBL index to extract column j's 4 bytes and repeat for each token
                        // Column j's bytes are at positions j*4, j*4+1, j*4+2, j*4+3 in w_chunk
                        // We want to create: [w[j*4], w[j*4+1], w[j*4+2], w[j*4+3]] repeated 4 times
                        let col_idx = vld1q_u8(
                            [
                                (j * 4) as u8,
                                (j * 4 + 1) as u8,
                                (j * 4 + 2) as u8,
                                (j * 4 + 3) as u8,
                                (j * 4) as u8,
                                (j * 4 + 1) as u8,
                                (j * 4 + 2) as u8,
                                (j * 4 + 3) as u8,
                                (j * 4) as u8,
                                (j * 4 + 1) as u8,
                                (j * 4 + 2) as u8,
                                (j * 4 + 3) as u8,
                                (j * 4) as u8,
                                (j * 4 + 1) as u8,
                                (j * 4 + 2) as u8,
                                (j * 4 + 3) as u8,
                            ]
                            .as_ptr(),
                        );

                        // Extract column j's weight bytes
                        let w_col = vqtbl1q_u8(w_chunk, col_idx);

                        // Lookup LOW nibbles in KVALUES
                        let w_lo = vqtbl1q_s8(values, vandq_u8(w_col, m4b));

                        // Dot product:
                        // result[0] = sum(w_lo[0..4] * i_chunk[0..4])   = token 0
                        // result[1] = sum(w_lo[4..8] * i_chunk[4..8])   = token 1
                        // result[2] = sum(w_lo[8..12] * i_chunk[8..12]) = token 2
                        // result[3] = sum(w_lo[12..16] * i_chunk[12..16]) = token 3
                        let dot = vdotq_s32(vzero, w_lo, i_chunk);

                        // Extract results and accumulate
                        let results = [
                            vgetq_lane_s32(dot, 0),
                            vgetq_lane_s32(dot, 1),
                            vgetq_lane_s32(dot, 2),
                            vgetq_lane_s32(dot, 3),
                        ];
                        for m in 0..4 {
                            sumf[m][j] += results[m] as f32 * inp_d[m] * w_d[j];
                        }
                    }
                }

                // Process elements 16-31 (high nibbles, input chunks 4-7)
                for k in 0..4 {
                    // Load 16 bytes of weight for this chunk (same as elements 0-15)
                    let w_chunk = vld1q_u8(w.qs.as_ptr().add(k * 16));

                    // Load 16 bytes of input for elements 16-31
                    let i_chunk = vld1q_s8(inp.qs.as_ptr().add(64 + k * 16));

                    // Process each column
                    for j in 0..4 {
                        let col_idx = vld1q_u8(
                            [
                                (j * 4) as u8,
                                (j * 4 + 1) as u8,
                                (j * 4 + 2) as u8,
                                (j * 4 + 3) as u8,
                                (j * 4) as u8,
                                (j * 4 + 1) as u8,
                                (j * 4 + 2) as u8,
                                (j * 4 + 3) as u8,
                                (j * 4) as u8,
                                (j * 4 + 1) as u8,
                                (j * 4 + 2) as u8,
                                (j * 4 + 3) as u8,
                                (j * 4) as u8,
                                (j * 4 + 1) as u8,
                                (j * 4 + 2) as u8,
                                (j * 4 + 3) as u8,
                            ]
                            .as_ptr(),
                        );

                        let w_col = vqtbl1q_u8(w_chunk, col_idx);

                        // Lookup HIGH nibbles in KVALUES
                        let w_hi = vqtbl1q_s8(values, vshrq_n_u8(w_col, 4));

                        // Dot product
                        let dot = vdotq_s32(vzero, w_hi, i_chunk);

                        // Extract results and accumulate
                        let results = [
                            vgetq_lane_s32(dot, 0),
                            vgetq_lane_s32(dot, 1),
                            vgetq_lane_s32(dot, 2),
                            vgetq_lane_s32(dot, 3),
                        ];
                        for m in 0..4 {
                            sumf[m][j] += results[m] as f32 * inp_d[m] * w_d[j];
                        }
                    }
                }
            }

            // Store results
            for m in 0..4 {
                for j in 0..4 {
                    let out_row = y * 4 + m;
                    let offset = out_row * out_features + x * 4 + j;
                    *output.get_unchecked_mut(offset) = sumf[m][j];
                }
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub unsafe fn gemm_iq4_nl_4x4_q8_0(
    _weight: &[BlockIQ4NLx4],
    _input: &[BlockQ8_0x4],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
    _n_tokens: usize,
) {
    unimplemented!("Interleaved GEMM requires aarch64 with DOTPROD");
}

// ============================================================================
// Q1_0 Interleaved GEMM (1-bit quantization)
// ============================================================================

/// Work parameters for Q1_0 interleaved GEMM
#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct WorkParamsQ1_0 {
    weight_ptr: *const BlockQ1_0x4,
    input_ptr: *const BlockQ8_0x4,
    output_ptr: *mut f32,
    nb: usize,
    out_features: usize,
    n_tokens: usize,
}

/// Q1_0 work function - process one token group (4 tokens) for one row group (4 columns)
#[cfg(target_arch = "aarch64")]
unsafe fn gemm_q1_0_work_fn(task_idx: usize, _tid: usize, data: *const u8) {
    let params = &*(data as *const WorkParamsQ1_0);

    let n_token_groups = params.n_tokens / 4;
    let row_group = task_idx / n_token_groups;
    let token_group = task_idx % n_token_groups;

    let weight_ptr = params.weight_ptr.add(row_group * params.nb);
    let input_ptr = params.input_ptr.add(token_group * params.nb);

    let row_start = token_group * 4;
    let col_start = row_group * 4;

    // Accumulators for 4 tokens x 4 columns
    let mut sumf: [[f32; 4]; 4] = [[0.0; 4]; 4];

    for b in 0..params.nb {
        let q1 = &*weight_ptr.add(b);
        let q8 = &*input_ptr.add(b);

        // Load Q1 scales (4 columns)
        let d: [f32; 4] = [
            fp16_to_fp32(q1.d[0]),
            fp16_to_fp32(q1.d[1]),
            fp16_to_fp32(q1.d[2]),
            fp16_to_fp32(q1.d[3]),
        ];

        // Load Q8 scales (4 tokens)
        let q8_d: [f32; 4] = [
            fp16_to_fp32(q8.d[0]),
            fp16_to_fp32(q8.d[1]),
            fp16_to_fp32(q8.d[2]),
            fp16_to_fp32(q8.d[3]),
        ];

        // Q1_0 has 32 values per block encoded as 4 bytes
        // Process each sub-block
        for k in 0..(QK4_0 / QK4_0) {
            for tile in 0..(QK4_0 / 4) {
                let bits_lo = q1.qs[k * 16 + 2 * tile];
                let bits_hi = q1.qs[k * 16 + 2 * tile + 1];

                for p in 0..4 {
                    // Get Q8 values for all 4 tokens
                    let q_vals: [f32; 4] = [
                        q8.qs[tile * 4 + p] as f32,
                        q8.qs[32 + tile * 4 + p] as f32,
                        q8.qs[64 + tile * 4 + p] as f32,
                        q8.qs[96 + tile * 4 + p] as f32,
                    ];

                    // Process each token and column
                    for m in 0..4 {
                        for j in 0..4 {
                            let sign = if j < 2 {
                                (bits_lo & (1u8 << (j * 4 + p))) != 0
                            } else {
                                (bits_hi & (1u8 << ((j - 2) * 4 + p))) != 0
                            };
                            let val = if sign {
                                d[j] * q8_d[m] * q_vals[m]
                            } else {
                                -d[j] * q8_d[m] * q_vals[m]
                            };
                            sumf[m][j] += val;
                        }
                    }
                }
            }
        }
    }

    // Store results
    for m in 0..4 {
        for j in 0..4 {
            let out_row = row_start + m;
            let offset = out_row * params.out_features + col_start + j;
            *params.output_ptr.add(offset) = sumf[m][j];
        }
    }
}

/// Q1_0 interleaved GEMM (4 columns x 4 tokens)
#[cfg(target_arch = "aarch64")]
pub unsafe fn gemm_q1_0_4x4_q8_0(
    weight: &[BlockQ1_0x4],
    input: &[BlockQ8_0x4],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_tokens: usize,
    n_threads: usize,
) {
    assert!(out_features % 4 == 0, "out_features must be multiple of 4");
    assert!(in_features % 32 == 0, "in_features must be multiple of 32");
    assert!(n_tokens % 4 == 0, "n_tokens must be multiple of 4");

    let nb = in_features / 32;
    let n_row_groups = out_features / 4;
    let n_token_groups = n_tokens / 4;

    let params = WorkParamsQ1_0 {
        weight_ptr: weight.as_ptr(),
        input_ptr: input.as_ptr(),
        output_ptr: output.as_mut_ptr(),
        nb,
        out_features,
        n_tokens,
    };

    let n_tasks = n_row_groups * n_token_groups;
    for task_idx in 0..n_tasks {
        gemm_q1_0_work_fn(task_idx, 0, &params as *const _ as *const u8);
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub unsafe fn gemm_q1_0_4x4_q8_0(
    _weight: &[BlockQ1_0x4],
    _input: &[BlockQ8_0x4],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
    _n_tokens: usize,
    _n_threads: usize,
) {
    unimplemented!("Interleaved GEMM requires aarch64 with DOTPROD");
}

// ============================================================================
// Q8_0 Interleaved GEMM (blocklen=8)
// ============================================================================

/// Interleaved GEMM for Q8_0x4 weights with Q8_0x4 input (blocklen=8)
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemm_q8_0_4x8_q8_0(
    weight: &[BlockQ8_0x4],
    input: &[BlockQ8_0x4],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_tokens: usize,
) {
    const QK: usize = 32;
    const NCOLS_INTERLEAVED: usize = 4;
    const BLOCKLEN: usize = 8;

    let nb = in_features / QK;
    assert!(
        out_features % NCOLS_INTERLEAVED == 0,
        "out_features must be multiple of 4"
    );
    assert!(n_tokens % 4 == 0, "n_tokens must be multiple of 4");
    assert!(nb > 0, "in_features must be multiple of 32");

    let n_row_groups = out_features / NCOLS_INTERLEAVED;
    let n_token_groups = n_tokens / 4;

    for y in 0..n_token_groups {
        for x in 0..n_row_groups {
            let w_ptr = weight.as_ptr().add(x * nb);
            let i_ptr = input.as_ptr().add(y * nb);

            let mut sumf = [[0.0f32; 4]; 4];

            for l in 0..nb {
                let w = &*w_ptr.add(l);
                let i = &*i_ptr.add(l);

                // Load scales
                let w_d: [f32; 4] = [
                    fp16_to_fp32(w.d[0]),
                    fp16_to_fp32(w.d[1]),
                    fp16_to_fp32(w.d[2]),
                    fp16_to_fp32(w.d[3]),
                ];
                let i_d: [f32; 4] = [
                    fp16_to_fp32(i.d[0]),
                    fp16_to_fp32(i.d[1]),
                    fp16_to_fp32(i.d[2]),
                    fp16_to_fp32(i.d[3]),
                ];

                // Process with blocklen=8
                for k in 0..(QK / BLOCKLEN) {
                    for m in 0..4 {
                        for j in 0..NCOLS_INTERLEAVED {
                            let mut sumi: i32 = 0;
                            for p in 0..BLOCKLEN {
                                let w_val =
                                    w.qs[k * NCOLS_INTERLEAVED * BLOCKLEN
                                        + j * BLOCKLEN
                                        + p]
                                        as i32;
                                let i_val = i.qs
                                    [k * 4 * BLOCKLEN + m * BLOCKLEN + p]
                                    as i32;
                                sumi += w_val * i_val;
                            }
                            sumf[m][j] += sumi as f32 * w_d[j] * i_d[m];
                        }
                    }
                }
            }

            // Store results
            for m in 0..4 {
                for j in 0..4 {
                    let offset = (y * 4 + m) * out_features + x * 4 + j;
                    *output.as_mut_ptr().add(offset) = sumf[m][j];
                }
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub unsafe fn gemm_q8_0_4x8_q8_0(
    _weight: &[BlockQ8_0x4],
    _input: &[BlockQ8_0x4],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
    _n_tokens: usize,
) {
    unimplemented!("Interleaved GEMM requires aarch64 with DOTPROD");
}

// ============================================================================
// Q2_K Interleaved GEMM
// ============================================================================

/// Work parameters for Q2_K interleaved GEMM
#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct WorkParamsQ2K {
    weight_ptr: *const BlockQ2_Kx8,
    input_ptr: *const BlockQ8_Kx4,
    output_ptr: *mut f32,
    nb: usize,
    out_features: usize,
    n_tokens: usize,
}

/// Q2_K work function - process one token group (4 tokens) for one row group (8 columns)
#[cfg(target_arch = "aarch64")]
unsafe fn gemm_q2_k_work_fn(task_idx: usize, _tid: usize, data: *const u8) {
    let params = &*(data as *const WorkParamsQ2K);

    let n_token_groups = params.n_tokens / 4;
    let row_group = task_idx / n_token_groups;
    let token_group = task_idx % n_token_groups;

    let weight_ptr = params.weight_ptr.add(row_group * params.nb);
    let input_ptr = params.input_ptr.add(token_group * params.nb);

    let row_start = token_group * 4;
    let col_start = row_group * 8;

    // Accumulators for 4 tokens x 8 columns
    let mut sumf: [[f32; 8]; 4] = [[0.0; 8]; 4];
    let mut sum_minf: [[f32; 8]; 4] = [[0.0; 8]; 4];

    for l in 0..params.nb {
        let q2 = &*weight_ptr.add(l);
        let q8 = &*input_ptr.add(l);

        // Load scales for all 8 columns
        let d: [f32; 8] = [
            fp16_to_fp32(q2.d[0]),
            fp16_to_fp32(q2.d[1]),
            fp16_to_fp32(q2.d[2]),
            fp16_to_fp32(q2.d[3]),
            fp16_to_fp32(q2.d[4]),
            fp16_to_fp32(q2.d[5]),
            fp16_to_fp32(q2.d[6]),
            fp16_to_fp32(q2.d[7]),
        ];
        let dmin: [f32; 8] = [
            fp16_to_fp32(q2.dmin[0]),
            fp16_to_fp32(q2.dmin[1]),
            fp16_to_fp32(q2.dmin[2]),
            fp16_to_fp32(q2.dmin[3]),
            fp16_to_fp32(q2.dmin[4]),
            fp16_to_fp32(q2.dmin[5]),
            fp16_to_fp32(q2.dmin[6]),
            fp16_to_fp32(q2.dmin[7]),
        ];

        // Process each sub-block
        for k in 0..(QK_K / 32) {
            let scales_0 = q2.scales.as_ptr().add((k / 4) * 64);
            let scales_1 = q2.scales.as_ptr().add((k / 4) * 64 + 16);
            let scales_2 = q2.scales.as_ptr().add((k / 4) * 64 + 32);
            let scales_3 = q2.scales.as_ptr().add((k / 4) * 64 + 48);

            for j in 0..8 {
                let offset = ((k / 2) % 2) + j * 2;

                for m in 0..4 {
                    let mut sumi: i32 = 0;
                    for i in 0..8 {
                        let q_byte = q2.qs[k * 64 + j * 8 + i];
                        let v0 = (q_byte & 3) as i32;
                        let v1 = ((q_byte >> 2) & 3) as i32;
                        let v2 = ((q_byte >> 4) & 3) as i32;
                        let v3 = ((q_byte >> 6) & 3) as i32;

                        let q8_base = (k >> 2) * 512 + (k % 4) * 32 + m * 8 + i;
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
                    sumf[m][j] += sumi as f32 * d[j] * q8.d[m];
                }
            }
        }

        // Apply min correction
        for sb in 0..8 {
            let mins = q2.scales.as_ptr().add(sb * 16);
            for m in 0..4 {
                for j in 0..8 {
                    sum_minf[m][j] += ((*mins.add(j * 2) >> 4) as f32
                        * q8.bsums[m * 16 + sb * 2] as f32
                        + (*mins.add(j * 2 + 1) >> 4) as f32
                            * q8.bsums[m * 16 + sb * 2 + 1] as f32)
                        * dmin[j]
                        * q8.d[m];
                }
            }
        }
    }

    // Store results
    for m in 0..4 {
        for j in 0..8 {
            let out_row = row_start + m;
            let offset = out_row * params.out_features + col_start + j;
            *params.output_ptr.add(offset) = sumf[m][j] - sum_minf[m][j];
        }
    }
}

/// Q2_K interleaved GEMM (8 columns x 4 tokens)
#[cfg(target_arch = "aarch64")]
pub unsafe fn gemm_q2_k_x8_q8_k_x4(
    weight: &[BlockQ2_Kx8],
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

    let params = WorkParamsQ2K {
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
        gemm_q2_k_work_fn,
        &params as *const _ as *const u8,
    );
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemm_q2_k_x8_q8_k_x4(
    _weight: &[BlockQ2_Kx8],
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
// K-quant 8x8 GEMM (blocklen=8 versions)
// ============================================================================

/// Q4_K 8x8 GEMM work function (blocklen=8)
#[cfg(target_arch = "aarch64")]
unsafe fn gemm_q4_k_8x8_work_fn(task_idx: usize, _tid: usize, data: *const u8) {
    let params = &*(data as *const WorkParamsQ4K_8x8);

    const BLOCKLEN: usize = 8;
    const NCOLS: usize = 8;

    let n_col_groups = params.out_features / 8;
    let col_group = task_idx % n_col_groups;
    let row_group = task_idx / n_col_groups;

    let weight_ptr = params.weight_ptr.add(col_group * params.nb);
    let input_ptr = params.input_ptr.add(row_group * params.nb);

    let row_start = row_group * 4;
    let col_start = col_group * 8;

    let mut sumf: [[f32; 8]; 4] = [[0.0; 8]; 4];
    let mut sum_minf: [[f32; 8]; 4] = [[0.0; 8]; 4];

    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    for b in 0..params.nb {
        let q4 = &*weight_ptr.add(b);
        let q8 = &*input_ptr.add(b);

        let d: [f32; 8] = [
            fp16_to_fp32(q4.d[0]),
            fp16_to_fp32(q4.d[1]),
            fp16_to_fp32(q4.d[2]),
            fp16_to_fp32(q4.d[3]),
            fp16_to_fp32(q4.d[4]),
            fp16_to_fp32(q4.d[5]),
            fp16_to_fp32(q4.d[6]),
            fp16_to_fp32(q4.d[7]),
        ];
        let dmin: [f32; 8] = [
            fp16_to_fp32(q4.dmin[0]),
            fp16_to_fp32(q4.dmin[1]),
            fp16_to_fp32(q4.dmin[2]),
            fp16_to_fp32(q4.dmin[3]),
            fp16_to_fp32(q4.dmin[4]),
            fp16_to_fp32(q4.dmin[5]),
            fp16_to_fp32(q4.dmin[6]),
            fp16_to_fp32(q4.dmin[7]),
        ];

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

        // Process sub-blocks with blocklen=8
        for k in 0..(QK_K / (2 * BLOCKLEN)) {
            let scales_0 = utmp.as_ptr() as *const u8;
            let scales_0 = scales_0.add((k / 4) * 32);
            let scales_1 = scales_0.add(16);

            for m in 0..4 {
                for j in 0..NCOLS {
                    let mut sumi: i32 = 0;
                    for i in 0..BLOCKLEN {
                        let qs_idx = k * NCOLS * BLOCKLEN + j * BLOCKLEN + i;
                        let q_byte = q4.qs[qs_idx];

                        let v0 = (q_byte & 0xF) as i32;
                        let v1 = (q_byte >> 4) as i32;

                        let a_idx = (k >> 2) * 256
                            + (k % 4) * 4 * BLOCKLEN
                            + m * BLOCKLEN
                            + i;
                        sumi += v0
                            * (q8.qs[a_idx] as i32)
                            * (*scales_0.add(j) as i32);
                        sumi += v1
                            * (q8.qs[a_idx + 128] as i32)
                            * (*scales_1.add(j) as i32);
                    }
                    sumf[m][j] += sumi as f32 * d[j] * q8.d[m];
                }
            }
        }

        // Apply min correction
        for sb in 0..8 {
            let mins = utmp.as_ptr() as *const u8;
            let mins = mins.add(8 + sb * 16);
            for m in 0..4 {
                let bsums = q8.bsums.as_ptr();
                let bsums = bsums.add((sb * 8) + (m * 4) - ((sb % 2) * 6));
                for j in 0..NCOLS {
                    sum_minf[m][j] += (*mins.add(j) as f32)
                        * ((*bsums.add(0) + *bsums.add(1)) as f32)
                        * dmin[j]
                        * q8.d[m];
                }
            }
        }
    }

    // Store results
    for m in 0..4 {
        for j in 0..8 {
            let out_row = row_start + m;
            let offset = out_row * params.out_features + col_start + j;
            *params.output_ptr.add(offset) = sumf[m][j] - sum_minf[m][j];
        }
    }
}

/// Work parameters for Q4_K 8x8 GEMM
#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct WorkParamsQ4K_8x8 {
    weight_ptr: *const BlockQ4_Kx8,
    input_ptr: *const BlockQ8_Kx4,
    output_ptr: *mut f32,
    nb: usize,
    out_features: usize,
    n_tokens: usize,
}

/// Q4_K 8x8 interleaved GEMM (blocklen=8)
#[cfg(target_arch = "aarch64")]
pub unsafe fn gemm_q4_k_8x8_q8_k_x4(
    weight: &[BlockQ4_Kx8],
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
    let n_row_groups = n_tokens / 4;
    let n_col_groups = out_features / 8;

    let params = WorkParamsQ4K_8x8 {
        weight_ptr: weight.as_ptr(),
        input_ptr: input.as_ptr(),
        output_ptr: output.as_mut_ptr(),
        nb,
        out_features,
        n_tokens,
    };

    crate::backend::thread_pool::parallel_stealing_raw(
        n_row_groups * n_col_groups,
        n_threads,
        gemm_q4_k_8x8_work_fn,
        &params as *const _ as *const u8,
    );
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemm_q4_k_8x8_q8_k_x4(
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

/// Q5_K 8x8 GEMM work function (blocklen=8)
#[cfg(target_arch = "aarch64")]
unsafe fn gemm_q5_k_8x8_work_fn(task_idx: usize, _tid: usize, data: *const u8) {
    let params = &*(data as *const WorkParamsQ5K_8x8);

    const BLOCKLEN: usize = 8;
    const NCOLS: usize = 8;

    let n_col_groups = params.out_features / 8;
    let col_group = task_idx % n_col_groups;
    let row_group = task_idx / n_col_groups;

    let weight_ptr = params.weight_ptr.add(col_group * params.nb);
    let input_ptr = params.input_ptr.add(row_group * params.nb);

    let row_start = row_group * 4;
    let col_start = col_group * 8;

    let mut sumf: [[f32; 8]; 4] = [[0.0; 8]; 4];
    let mut sum_minf: [[f32; 8]; 4] = [[0.0; 8]; 4];

    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    for b in 0..params.nb {
        let q5 = &*weight_ptr.add(b);
        let q8 = &*input_ptr.add(b);

        let d: [f32; 8] = [
            fp16_to_fp32(q5.d[0]),
            fp16_to_fp32(q5.d[1]),
            fp16_to_fp32(q5.d[2]),
            fp16_to_fp32(q5.d[3]),
            fp16_to_fp32(q5.d[4]),
            fp16_to_fp32(q5.d[5]),
            fp16_to_fp32(q5.d[6]),
            fp16_to_fp32(q5.d[7]),
        ];
        let dmin: [f32; 8] = [
            fp16_to_fp32(q5.dmin[0]),
            fp16_to_fp32(q5.dmin[1]),
            fp16_to_fp32(q5.dmin[2]),
            fp16_to_fp32(q5.dmin[3]),
            fp16_to_fp32(q5.dmin[4]),
            fp16_to_fp32(q5.dmin[5]),
            fp16_to_fp32(q5.dmin[6]),
            fp16_to_fp32(q5.dmin[7]),
        ];

        // Decode scales for 8 sub-blocks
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

        // Process sub-blocks with blocklen=8
        for k in 0..(QK_K / (2 * BLOCKLEN)) {
            let scales_0 = utmp.as_ptr() as *const u8;
            let scales_0 = scales_0.add((k / 4) * 32);
            let scales_1 = scales_0.add(16);

            for m in 0..4 {
                for j in 0..NCOLS {
                    let mut sumi: i32 = 0;
                    for i in 0..BLOCKLEN {
                        let qs_idx = k * NCOLS * BLOCKLEN + j * BLOCKLEN + i;
                        let q_byte = q5.qs[qs_idx];

                        let v0 = (q_byte & 0xF) as i32;
                        let v1 = (q_byte >> 4) as i32;

                        // Get high bit for 5-bit value
                        let bit_idx = qs_idx;
                        let qh_idx = bit_idx / 8;
                        let qh_bit = bit_idx % 8;
                        let high_bit = if (q5.qh[qh_idx] & (1u8 << qh_bit)) != 0
                        {
                            16
                        } else {
                            0
                        };

                        let v0 = v0 | high_bit;
                        let v1 = v1 | (high_bit >> 4);

                        let a_idx = (k >> 2) * 256
                            + (k % 4) * 4 * BLOCKLEN
                            + m * BLOCKLEN
                            + i;
                        sumi += v0
                            * (q8.qs[a_idx] as i32)
                            * (*scales_0.add(j) as i32);
                        sumi += v1
                            * (q8.qs[a_idx + 128] as i32)
                            * (*scales_1.add(j) as i32);
                    }
                    sumf[m][j] += sumi as f32 * d[j] * q8.d[m];
                }
            }
        }

        // Apply min correction
        for sb in 0..8 {
            let mins = utmp.as_ptr() as *const u8;
            let mins = mins.add(8 + sb * 16);
            for m in 0..4 {
                let bsums = q8.bsums.as_ptr();
                let bsums = bsums.add((sb * 8) + (m * 4) - ((sb % 2) * 6));
                for j in 0..NCOLS {
                    sum_minf[m][j] += (*mins.add(j) as f32)
                        * ((*bsums.add(0) + *bsums.add(1)) as f32)
                        * dmin[j]
                        * q8.d[m];
                }
            }
        }
    }

    // Store results
    for m in 0..4 {
        for j in 0..8 {
            let out_row = row_start + m;
            let offset = out_row * params.out_features + col_start + j;
            *params.output_ptr.add(offset) = sumf[m][j] - sum_minf[m][j];
        }
    }
}

/// Work parameters for Q5_K 8x8 GEMM
#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct WorkParamsQ5K_8x8 {
    weight_ptr: *const BlockQ5_Kx8,
    input_ptr: *const BlockQ8_Kx4,
    output_ptr: *mut f32,
    nb: usize,
    out_features: usize,
    n_tokens: usize,
}

/// Q5_K 8x8 interleaved GEMM (blocklen=8)
#[cfg(target_arch = "aarch64")]
pub unsafe fn gemm_q5_k_8x8_q8_k_x4(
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
    let n_row_groups = n_tokens / 4;
    let n_col_groups = out_features / 8;

    let params = WorkParamsQ5K_8x8 {
        weight_ptr: weight.as_ptr(),
        input_ptr: input.as_ptr(),
        output_ptr: output.as_mut_ptr(),
        nb,
        out_features,
        n_tokens,
    };

    crate::backend::thread_pool::parallel_stealing_raw(
        n_row_groups * n_col_groups,
        n_threads,
        gemm_q5_k_8x8_work_fn,
        &params as *const _ as *const u8,
    );
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemm_q5_k_8x8_q8_k_x4(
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

/// Q6_K 8x8 GEMM work function (blocklen=8)
#[cfg(target_arch = "aarch64")]
unsafe fn gemm_q6_k_8x8_work_fn(task_idx: usize, _tid: usize, data: *const u8) {
    let params = &*(data as *const WorkParamsQ6K_8x8);

    const BLOCKLEN: usize = 8;
    const NCOLS: usize = 8;
    const BLOCKS_PER_HALF: usize = 64 / BLOCKLEN; // 8
    const Q8_HALF_STRIDE: usize = 512;
    const Q8_LOW_HIGH_STEP: usize = 256;

    let n_col_groups = params.out_features / 8;
    let col_group = task_idx % n_col_groups;
    let row_group = task_idx / n_col_groups;

    let weight_ptr = params.weight_ptr.add(col_group * params.nb);
    let input_ptr = params.input_ptr.add(row_group * params.nb);

    let row_start = row_group * 4;
    let col_start = col_group * 8;

    let mut sumf: [[f32; 8]; 4] = [[0.0; 8]; 4];

    for b in 0..params.nb {
        let q6 = &*weight_ptr.add(b);
        let q8 = &*input_ptr.add(b);

        let d: [f32; 8] = [
            fp16_to_fp32(q6.d[0]),
            fp16_to_fp32(q6.d[1]),
            fp16_to_fp32(q6.d[2]),
            fp16_to_fp32(q6.d[3]),
            fp16_to_fp32(q6.d[4]),
            fp16_to_fp32(q6.d[5]),
            fp16_to_fp32(q6.d[6]),
            fp16_to_fp32(q6.d[7]),
        ];

        // Following reference's ggml_gemm_q6_K_NxM_q8_K_generic_impl
        for k in 0..(QK_K / (2 * BLOCKLEN)) {
            // 16 iterations
            let base_l =
                (k / BLOCKS_PER_HALF) * 128 + (k % BLOCKS_PER_HALF) * BLOCKLEN;
            let base_h = base_l + 64;

            let scale_idx_l = base_l / 16; // 0..15
            let scale_idx_h = base_h / 16; // 0..15

            let qh_shift_l = ((base_l % 128) / 32) * 2;
            let qh_shift_h = ((base_h % 128) / 32) * 2;

            let qh_half_l = (base_l / 128) * 32;
            let qh_half_h = (base_h / 128) * 32;

            let q8_base = (k / BLOCKS_PER_HALF) * Q8_HALF_STRIDE
                + (k % BLOCKS_PER_HALF) * (BLOCKLEN * 4);

            for m in 0..4 {
                for j in 0..NCOLS {
                    let scale_l = q6.scales[scale_idx_l * NCOLS + j] as i32;
                    let scale_h = q6.scales[scale_idx_h * NCOLS + j] as i32;

                    let mut sumi_l: i32 = 0;
                    let mut sumi_h: i32 = 0;

                    for i in 0..BLOCKLEN {
                        let ql_pos = k * NCOLS * BLOCKLEN + j * BLOCKLEN + i;
                        let l_4 = (q6.ql[ql_pos] & 0xF) as i32;
                        let hi_4 = ((q6.ql[ql_pos] >> 4) & 0xF) as i32;

                        // High bits for low part
                        let qh_idx_l = qh_half_l + ((base_l + i) % 32);
                        let qh_chunk_l = qh_idx_l / BLOCKLEN;
                        let qh_pos_l = qh_idx_l % BLOCKLEN;
                        let qh_offset_l = qh_chunk_l * (BLOCKLEN * NCOLS)
                            + j * BLOCKLEN
                            + qh_pos_l;
                        let hi_2_l =
                            ((q6.qh[qh_offset_l] >> qh_shift_l) & 0x3) as i32;

                        // High bits for high part
                        let qh_idx_h = qh_half_h + ((base_h + i) % 32);
                        let qh_chunk_h = qh_idx_h / BLOCKLEN;
                        let qh_pos_h = qh_idx_h % BLOCKLEN;
                        let qh_offset_h = qh_chunk_h * (BLOCKLEN * NCOLS)
                            + j * BLOCKLEN
                            + qh_pos_h;
                        let hi_2_h =
                            ((q6.qh[qh_offset_h] >> qh_shift_h) & 0x3) as i32;

                        // Decode 6-bit values (subtract 32 for signed)
                        let q_l = ((hi_2_l << 4) | l_4) - 32;
                        let q_h = ((hi_2_h << 4) | hi_4) - 32;

                        let q8_l = q8.qs[q8_base + m * BLOCKLEN + i] as i32;
                        let q8_h = q8.qs
                            [q8_base + m * BLOCKLEN + i + Q8_LOW_HIGH_STEP]
                            as i32;

                        sumi_l += q_l * q8_l;
                        sumi_h += q_h * q8_h;
                    }

                    sumf[m][j] += (sumi_l * scale_l + sumi_h * scale_h) as f32
                        * d[j]
                        * q8.d[m];
                }
            }
        }
    }

    // Store results
    for m in 0..4 {
        for j in 0..8 {
            let out_row = row_start + m;
            let offset = out_row * params.out_features + col_start + j;
            *params.output_ptr.add(offset) = sumf[m][j];
        }
    }
}

/// Work parameters for Q6_K 8x8 GEMM
#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct WorkParamsQ6K_8x8 {
    weight_ptr: *const BlockQ6_Kx8,
    input_ptr: *const BlockQ8_Kx4,
    output_ptr: *mut f32,
    nb: usize,
    out_features: usize,
    n_tokens: usize,
}

/// Q6_K 8x8 interleaved GEMM (blocklen=8)
#[cfg(target_arch = "aarch64")]
pub unsafe fn gemm_q6_k_8x8_q8_k_x4(
    weight: &[BlockQ6_Kx8],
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
    let n_row_groups = n_tokens / 4;
    let n_col_groups = out_features / 8;

    let params = WorkParamsQ6K_8x8 {
        weight_ptr: weight.as_ptr(),
        input_ptr: input.as_ptr(),
        output_ptr: output.as_mut_ptr(),
        nb,
        out_features,
        n_tokens,
    };

    crate::backend::thread_pool::parallel_stealing_raw(
        n_row_groups * n_col_groups,
        n_threads,
        gemm_q6_k_8x8_work_fn,
        &params as *const _ as *const u8,
    );
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemm_q6_k_8x8_q8_k_x4(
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
// K-quant 8x4 GEMM (blocklen=4 versions)
// ============================================================================

/// Work parameters for Q4_K 8x4 GEMM
#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct WorkParamsQ4K_8x4 {
    weight_ptr: *const BlockQ4_Kx8,
    input_ptr: *const BlockQ8_Kx4,
    output_ptr: *mut f32,
    nb: usize,
    out_features: usize,
    n_tokens: usize,
}

/// Q4_K 8x4 GEMM work function (blocklen=4)
/// Uses NEON DOTPROD for high performance
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn gemm_q4_k_8x4_work_fn(task_idx: usize, _tid: usize, data: *const u8) {
    let params = &*(data as *const WorkParamsQ4K_8x4);

    const BLOCKLEN: usize = 4;
    const NCOLS: usize = 8;
    const Q8_BLOCKLEN: usize = 4; // 4 rows interleaved in Q8_Kx4
    const ACC_SIZE: usize = 8; // 2 row pairs × 4 col pairs

    let n_col_groups = params.out_features / NCOLS;
    let col_group = task_idx % n_col_groups;
    let row_group = task_idx / n_col_groups;

    let weight_ptr = params.weight_ptr.add(col_group * params.nb);
    let input_ptr = params.input_ptr.add(row_group * params.nb);

    let row_start = row_group * Q8_BLOCKLEN;
    let col_start = col_group * NCOLS;

    let m4b = vdupq_n_u8(0x0f);
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    // 8 accumulators: 2 row pairs × 4 col pairs
    let mut acc_f32: [float32x4_t; ACC_SIZE] = [
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
    ];

    for b in 0..params.nb {
        let q4 = &*weight_ptr.add(b);
        let q8 = &*input_ptr.add(b);

        // Load scales and mins using fp16_to_fp32 (avoiding unstable f16 intrinsics)
        let d_arr: [f32; 8] = [
            fp16_to_fp32(q4.d[0]),
            fp16_to_fp32(q4.d[1]),
            fp16_to_fp32(q4.d[2]),
            fp16_to_fp32(q4.d[3]),
            fp16_to_fp32(q4.d[4]),
            fp16_to_fp32(q4.d[5]),
            fp16_to_fp32(q4.d[6]),
            fp16_to_fp32(q4.d[7]),
        ];
        let dmin_arr: [f32; 8] = [
            fp16_to_fp32(q4.dmin[0]),
            fp16_to_fp32(q4.dmin[1]),
            fp16_to_fp32(q4.dmin[2]),
            fp16_to_fp32(q4.dmin[3]),
            fp16_to_fp32(q4.dmin[4]),
            fp16_to_fp32(q4.dmin[5]),
            fp16_to_fp32(q4.dmin[6]),
            fp16_to_fp32(q4.dmin[7]),
        ];

        let q4_d_0123 = vld1q_f32(d_arr.as_ptr());
        let q4_d_4567 = vld1q_f32(d_arr.as_ptr().add(4));
        let q8_d_0123 = vld1q_f32(q8.d.as_ptr());
        let q4_dmin_0123 = vld1q_f32(dmin_arr.as_ptr());
        let q4_dmin_4567 = vld1q_f32(dmin_arr.as_ptr().add(4));

        // Precompute scale and min multipliers for each row (unrolled to use const lane)
        let sbd_scale_0123: [float32x4_t; Q8_BLOCKLEN] = [
            vmulq_laneq_f32(q4_d_0123, q8_d_0123, 0),
            vmulq_laneq_f32(q4_d_0123, q8_d_0123, 1),
            vmulq_laneq_f32(q4_d_0123, q8_d_0123, 2),
            vmulq_laneq_f32(q4_d_0123, q8_d_0123, 3),
        ];
        let sbd_scale_4567: [float32x4_t; Q8_BLOCKLEN] = [
            vmulq_laneq_f32(q4_d_4567, q8_d_0123, 0),
            vmulq_laneq_f32(q4_d_4567, q8_d_0123, 1),
            vmulq_laneq_f32(q4_d_4567, q8_d_0123, 2),
            vmulq_laneq_f32(q4_d_4567, q8_d_0123, 3),
        ];
        let sbd_min_0123: [float32x4_t; Q8_BLOCKLEN] = [
            vmulq_laneq_f32(q4_dmin_0123, q8_d_0123, 0),
            vmulq_laneq_f32(q4_dmin_0123, q8_d_0123, 1),
            vmulq_laneq_f32(q4_dmin_0123, q8_d_0123, 2),
            vmulq_laneq_f32(q4_dmin_0123, q8_d_0123, 3),
        ];
        let sbd_min_4567: [float32x4_t; Q8_BLOCKLEN] = [
            vmulq_laneq_f32(q4_dmin_4567, q8_d_0123, 0),
            vmulq_laneq_f32(q4_dmin_4567, q8_d_0123, 1),
            vmulq_laneq_f32(q4_dmin_4567, q8_d_0123, 2),
            vmulq_laneq_f32(q4_dmin_4567, q8_d_0123, 3),
        ];

        // Precompute bsums for bias correction
        let bsums: [int16x8_t; Q8_BLOCKLEN] = [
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
        let mut bsums_arr: [[i16; 8]; QK_K / 64] = [[0; 8]; QK_K / 64];
        for q8_row in 0..Q8_BLOCKLEN {
            vst1q_s16(bsums_arr[q8_row].as_mut_ptr(), bsums[q8_row]);
        }

        // Bias accumulators
        let mut bias_acc: [int32x4_t; ACC_SIZE] = [
            vdupq_n_s32(0),
            vdupq_n_s32(0),
            vdupq_n_s32(0),
            vdupq_n_s32(0),
            vdupq_n_s32(0),
            vdupq_n_s32(0),
            vdupq_n_s32(0),
            vdupq_n_s32(0),
        ];

        // Process sub-blocks (QK_K / 64 = 4 sub-blocks)
        for sb in 0..(QK_K / 64) {
            // Int accumulators for qs vecdot (4 row x 2 col quartets)
            let mut acc_lo: [int32x4_t; ACC_SIZE] = [
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
            ];
            let mut acc_hi: [int32x4_t; ACC_SIZE] = [
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
            ];

            // Decode scales for this sub-block
            let mut q4sb_scales: [int16x8_t; 2] =
                [vdupq_n_s16(0), vdupq_n_s16(0)];
            let mut q4sb_mins: [int16x8_t; 2] =
                [vdupq_n_s16(0), vdupq_n_s16(0)];

            for i in 0..2 {
                let offset = sb * 24 + i * 12;
                let mut sm: [u32; 3] = [0, 0, 0];
                std::ptr::copy_nonoverlapping(
                    q4.scales.as_ptr().add(offset),
                    sm.as_mut_ptr() as *mut u8,
                    12,
                );

                // Decode mins
                let mins_0_3 = sm[1] & KMASK1;
                let mins_4_7 =
                    ((sm[2] >> 4) & KMASK2) | (((sm[1] >> 6) & KMASK3) << 4);
                let mins_u32: [u32; 2] = [mins_0_3, mins_4_7];
                q4sb_mins[i] = vreinterpretq_s16_u16(vmovl_u8(
                    vreinterpret_u8_u32(vld1_u32(&mins_u32[0])),
                ));

                // Decode scales
                let scales_u32: [u32; 2] = [
                    sm[0] & KMASK1,
                    (sm[2] & KMASK2) | (((sm[0] >> 6) & KMASK3) << 4),
                ];
                let mut scales_bytes: [u8; 8] = [0; 8];
                std::ptr::copy_nonoverlapping(
                    scales_u32.as_ptr() as *const u8,
                    scales_bytes.as_mut_ptr(),
                    8,
                );
                q4sb_scales[i] = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(
                    scales_bytes.as_ptr(),
                )));
            }

            // Process 8 reads per sub-block (8 * 16 bytes = 128 QS values per row)
            const READS_PER_SB: usize = 8;
            for k in 0..READS_PER_SB {
                let q8_blk0 = vld1q_s8(q8.qs.as_ptr().add(sb * 256 + k * 16));
                let q8_blk1 =
                    vld1q_s8(q8.qs.as_ptr().add(sb * 256 + k * 16 + 128));

                // Load Q4 data for columns 0-3 and 4-7
                let q4_0123 = vld1q_u8(q4.qs.as_ptr().add(sb * QK_K + 32 * k));
                let q4_4567 =
                    vld1q_u8(q4.qs.as_ptr().add(sb * QK_K + 32 * k + 16));

                // Extract low and high nibbles
                let q4_0123_lo = vreinterpretq_s8_u8(vandq_u8(q4_0123, m4b));
                let q4_0123_hi = vreinterpretq_s8_u8(vshrq_n_u8(q4_0123, 4));
                let q4_4567_lo = vreinterpretq_s8_u8(vandq_u8(q4_4567, m4b));
                let q4_4567_hi = vreinterpretq_s8_u8(vshrq_n_u8(q4_4567, 4));

                // Compute dot products using lane operations
                // acc_lo: low nibbles, columns 0-3
                acc_lo[0] = vdotq_laneq_s32(acc_lo[0], q4_0123_lo, q8_blk0, 0);
                acc_lo[1] = vdotq_laneq_s32(acc_lo[1], q4_0123_lo, q8_blk0, 1);
                acc_lo[2] = vdotq_laneq_s32(acc_lo[2], q4_0123_lo, q8_blk0, 2);
                acc_lo[3] = vdotq_laneq_s32(acc_lo[3], q4_0123_lo, q8_blk0, 3);

                // acc_hi: high nibbles, columns 0-3
                acc_hi[0] = vdotq_laneq_s32(acc_hi[0], q4_0123_hi, q8_blk1, 0);
                acc_hi[1] = vdotq_laneq_s32(acc_hi[1], q4_0123_hi, q8_blk1, 1);
                acc_hi[2] = vdotq_laneq_s32(acc_hi[2], q4_0123_hi, q8_blk1, 2);
                acc_hi[3] = vdotq_laneq_s32(acc_hi[3], q4_0123_hi, q8_blk1, 3);

                // acc_lo[4-7]: low nibbles, columns 4-7
                acc_lo[4] = vdotq_laneq_s32(acc_lo[4], q4_4567_lo, q8_blk0, 0);
                acc_lo[5] = vdotq_laneq_s32(acc_lo[5], q4_4567_lo, q8_blk0, 1);
                acc_lo[6] = vdotq_laneq_s32(acc_lo[6], q4_4567_lo, q8_blk0, 2);
                acc_lo[7] = vdotq_laneq_s32(acc_lo[7], q4_4567_lo, q8_blk0, 3);

                // acc_hi[4-7]: high nibbles, columns 4-7
                acc_hi[4] = vdotq_laneq_s32(acc_hi[4], q4_4567_hi, q8_blk1, 0);
                acc_hi[5] = vdotq_laneq_s32(acc_hi[5], q4_4567_hi, q8_blk1, 1);
                acc_hi[6] = vdotq_laneq_s32(acc_hi[6], q4_4567_hi, q8_blk1, 2);
                acc_hi[7] = vdotq_laneq_s32(acc_hi[7], q4_4567_hi, q8_blk1, 3);
            }

            // Apply scales and accumulate
            let sc_0123_lo = vget_low_s16(q4sb_scales[0]);
            let sc_4567_lo = vget_high_s16(q4sb_scales[0]);
            let sc_0123_hi = vget_low_s16(q4sb_scales[1]);
            let sc_4567_hi = vget_high_s16(q4sb_scales[1]);

            for row in 0..Q8_BLOCKLEN {
                // Scale and sum for columns 0-3
                let sumf_0123 = vcvtq_f32_s32(vaddq_s32(
                    vmulq_s32(vmovl_s16(sc_0123_lo), acc_lo[row]),
                    vmulq_s32(vmovl_s16(sc_0123_hi), acc_hi[row]),
                ));
                acc_f32[2 * row] =
                    vfmaq_f32(acc_f32[2 * row], sbd_scale_0123[row], sumf_0123);

                // Scale and sum for columns 4-7
                let sumf_4567 = vcvtq_f32_s32(vaddq_s32(
                    vmulq_s32(vmovl_s16(sc_4567_lo), acc_lo[row + 4]),
                    vmulq_s32(vmovl_s16(sc_4567_hi), acc_hi[row + 4]),
                ));
                acc_f32[2 * row + 1] = vfmaq_f32(
                    acc_f32[2 * row + 1],
                    sbd_scale_4567[row],
                    sumf_4567,
                );

                // Bias accumulation
                let bsums_vec_lo = vdup_n_s16(bsums_arr[sb][row * 2]);
                let bsums_vec_hi = vdup_n_s16(bsums_arr[sb][row * 2 + 1]);

                // Bias for columns 0-3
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

                // Bias for columns 4-7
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
            }
        }

        // Apply min correction
        for row in 0..Q8_BLOCKLEN {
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
    for i in 0..Q8_BLOCKLEN {
        let row = row_start + i;
        for j in 0..2 {
            let col = col_start + j * 4;
            let offset = row * params.out_features + col;
            vst1q_f32(params.output_ptr.add(offset), acc_f32[2 * i + j]);
        }
    }
}

/// Q4_K 8x4 GEMM (blocklen=4)
/// Weight: BlockQ4_Kx8 (8 columns interleaved)
/// Input: BlockQ8_Kx4 (4 rows interleaved)
#[cfg(target_arch = "aarch64")]
pub unsafe fn gemm_q4_k_8x4_q8_k_x4(
    weight: &[BlockQ4_Kx8],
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
    let n_row_groups = n_tokens / 4;
    let n_col_groups = out_features / 8;

    let params = WorkParamsQ4K_8x4 {
        weight_ptr: weight.as_ptr(),
        input_ptr: input.as_ptr(),
        output_ptr: output.as_mut_ptr(),
        nb,
        out_features,
        n_tokens,
    };

    crate::backend::thread_pool::parallel_stealing_raw(
        n_row_groups * n_col_groups,
        n_threads,
        gemm_q4_k_8x4_work_fn,
        &params as *const _ as *const u8,
    );
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemm_q4_k_8x4_q8_k_x4(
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

/// Work parameters for Q5_K 8x4 GEMM
#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct WorkParamsQ5K_8x4 {
    weight_ptr: *const BlockQ5_Kx8,
    input_ptr: *const BlockQ8_Kx4,
    output_ptr: *mut f32,
    nb: usize,
    out_features: usize,
    n_tokens: usize,
    chunk_size: usize,
    n_col_groups: usize,
}

/// Q5_K 8x4 GEMM work function (blocklen=4)
/// Uses NEON DOTPROD for high performance
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn gemm_q5_k_8x4_work_fn(task_idx: usize, _tid: usize, data: *const u8) {
    let params = &*(data as *const WorkParamsQ5K_8x4);

    const BLOCKLEN: usize = 4;
    const NCOLS: usize = 8;
    const Q8_BLOCKLEN: usize = 4;
    const ACC_SIZE: usize = 8;

    let n_col_groups = params.out_features / NCOLS;
    let col_group = task_idx % n_col_groups;
    let row_group = task_idx / n_col_groups;

    let weight_ptr = params.weight_ptr.add(col_group * params.nb);
    let input_ptr = params.input_ptr.add(row_group * params.nb);

    let row_start = row_group * Q8_BLOCKLEN;
    let col_start = col_group * NCOLS;

    let m4b = vdupq_n_u8(0x0f);
    let mone = vdupq_n_u8(1);
    let mtwo = vdupq_n_u8(2);
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    let mut acc_f32: [float32x4_t; ACC_SIZE] = [
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
    ];

    for b in 0..params.nb {
        let q5 = &*weight_ptr.add(b);
        let q8 = &*input_ptr.add(b);

        // Load scales and mins using fp16_to_fp32
        let d_arr: [f32; 8] = [
            fp16_to_fp32(q5.d[0]),
            fp16_to_fp32(q5.d[1]),
            fp16_to_fp32(q5.d[2]),
            fp16_to_fp32(q5.d[3]),
            fp16_to_fp32(q5.d[4]),
            fp16_to_fp32(q5.d[5]),
            fp16_to_fp32(q5.d[6]),
            fp16_to_fp32(q5.d[7]),
        ];
        let dmin_arr: [f32; 8] = [
            fp16_to_fp32(q5.dmin[0]),
            fp16_to_fp32(q5.dmin[1]),
            fp16_to_fp32(q5.dmin[2]),
            fp16_to_fp32(q5.dmin[3]),
            fp16_to_fp32(q5.dmin[4]),
            fp16_to_fp32(q5.dmin[5]),
            fp16_to_fp32(q5.dmin[6]),
            fp16_to_fp32(q5.dmin[7]),
        ];

        let q5_d_0123 = vld1q_f32(d_arr.as_ptr());
        let q5_d_4567 = vld1q_f32(d_arr.as_ptr().add(4));
        let q8_d_0123 = vld1q_f32(q8.d.as_ptr());
        let q5_dmin_0123 = vld1q_f32(dmin_arr.as_ptr());
        let q5_dmin_4567 = vld1q_f32(dmin_arr.as_ptr().add(4));

        // Precompute scale and min multipliers (unrolled)
        let sbd_scale_0123: [float32x4_t; Q8_BLOCKLEN] = [
            vmulq_laneq_f32(q5_d_0123, q8_d_0123, 0),
            vmulq_laneq_f32(q5_d_0123, q8_d_0123, 1),
            vmulq_laneq_f32(q5_d_0123, q8_d_0123, 2),
            vmulq_laneq_f32(q5_d_0123, q8_d_0123, 3),
        ];
        let sbd_scale_4567: [float32x4_t; Q8_BLOCKLEN] = [
            vmulq_laneq_f32(q5_d_4567, q8_d_0123, 0),
            vmulq_laneq_f32(q5_d_4567, q8_d_0123, 1),
            vmulq_laneq_f32(q5_d_4567, q8_d_0123, 2),
            vmulq_laneq_f32(q5_d_4567, q8_d_0123, 3),
        ];
        let sbd_min_0123: [float32x4_t; Q8_BLOCKLEN] = [
            vmulq_laneq_f32(q5_dmin_0123, q8_d_0123, 0),
            vmulq_laneq_f32(q5_dmin_0123, q8_d_0123, 1),
            vmulq_laneq_f32(q5_dmin_0123, q8_d_0123, 2),
            vmulq_laneq_f32(q5_dmin_0123, q8_d_0123, 3),
        ];
        let sbd_min_4567: [float32x4_t; Q8_BLOCKLEN] = [
            vmulq_laneq_f32(q5_dmin_4567, q8_d_0123, 0),
            vmulq_laneq_f32(q5_dmin_4567, q8_d_0123, 1),
            vmulq_laneq_f32(q5_dmin_4567, q8_d_0123, 2),
            vmulq_laneq_f32(q5_dmin_4567, q8_d_0123, 3),
        ];

        // Precompute bsums - layout: bsums_arr[subblock][row_data]
        // Following reference's layout: bsums_arr[sb][row*2] and bsums_arr[sb][row*2+1]
        let bsums: [int16x8_t; Q8_BLOCKLEN] = [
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
        let mut bsums_arr: [[i16; 8]; QK_K / 64] = [[0; 8]; QK_K / 64];
        for q8_row in 0..Q8_BLOCKLEN {
            // Extract pairwise sums for this token
            let mut tmp: [i16; 8] = [0; 8];
            vst1q_s16(tmp.as_mut_ptr(), bsums[q8_row]);
            // Store to bsums_arr in the correct layout:
            // bsums_arr[sb][row*2] and bsums_arr[sb][row*2+1] contain token row's sums for subblock sb
            for sb in 0..(QK_K / 64) {
                bsums_arr[sb][q8_row * 2] = tmp[2 * sb];
                bsums_arr[sb][q8_row * 2 + 1] = tmp[2 * sb + 1];
            }
        }

        // Bias accumulators
        let mut bias_acc: [int32x4_t; ACC_SIZE] = [
            vdupq_n_s32(0),
            vdupq_n_s32(0),
            vdupq_n_s32(0),
            vdupq_n_s32(0),
            vdupq_n_s32(0),
            vdupq_n_s32(0),
            vdupq_n_s32(0),
            vdupq_n_s32(0),
        ];

        // Load high bits for 5-bit values (2 column groups)
        // Following reference's NEON implementation layout
        let mut qh: [[uint8x16_t; 8]; 2] = [[vdupq_n_u8(0); 8]; 2];
        for c in 0..2 {
            for i in 0..8 {
                qh[c][i] = vld1q_u8(q5.qh.as_ptr().add(i * 32 + 16 * c));
            }
        }

        // Process sub-blocks
        for sb in 0..(QK_K / 64) {
            let mut acc_lo: [int32x4_t; ACC_SIZE] = [
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
            ];
            let mut acc_hi: [int32x4_t; ACC_SIZE] = [
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
            ];

            // Decode scales for this sub-block
            let mut q5sb_scales: [int16x8_t; 2] =
                [vdupq_n_s16(0), vdupq_n_s16(0)];
            let mut q5sb_mins: [int16x8_t; 2] =
                [vdupq_n_s16(0), vdupq_n_s16(0)];

            for i in 0..2 {
                let offset = sb * 24 + i * 12;
                let mut sm: [u32; 3] = [0, 0, 0];
                std::ptr::copy_nonoverlapping(
                    q5.scales.as_ptr().add(offset),
                    sm.as_mut_ptr() as *mut u8,
                    12,
                );

                let mins_0_3 = sm[1] & KMASK1;
                let mins_4_7 =
                    ((sm[2] >> 4) & KMASK2) | (((sm[1] >> 6) & KMASK3) << 4);
                let mins_u32: [u32; 2] = [mins_0_3, mins_4_7];
                q5sb_mins[i] = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(
                    mins_u32.as_ptr() as *const u8,
                )));

                let scales_u32: [u32; 2] = [
                    sm[0] & KMASK1,
                    (sm[2] & KMASK2) | (((sm[0] >> 6) & KMASK3) << 4),
                ];
                let mut scales_bytes: [u8; 8] = [0; 8];
                std::ptr::copy_nonoverlapping(
                    scales_u32.as_ptr() as *const u8,
                    scales_bytes.as_mut_ptr(),
                    8,
                );
                q5sb_scales[i] = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(
                    scales_bytes.as_ptr(),
                )));
            }

            // Process 8 reads per sub-block
            for k in 0..8 {
                let q8_blk0 = vld1q_s8(q8.qs.as_ptr().add(sb * 256 + k * 16));
                let q8_blk1 =
                    vld1q_s8(q8.qs.as_ptr().add(sb * 256 + k * 16 + 128));

                let q5_0123 = vld1q_u8(q5.qs.as_ptr().add(sb * QK_K + 32 * k));
                let q5_4567 =
                    vld1q_u8(q5.qs.as_ptr().add(sb * QK_K + 32 * k + 16));

                // Extract high bits for 5-bit values
                let hbit_lo_0123 = vandq_u8(qh[0][k], mone);
                let hbit_hi_0123 = vshlq_n_u8(vandq_u8(qh[0][k], mtwo), 3);
                qh[0][k] = vshrq_n_u8(qh[0][k], 2);

                let hbit_lo_4567 = vandq_u8(qh[1][k], mone);
                let hbit_hi_4567 = vshlq_n_u8(vandq_u8(qh[1][k], mtwo), 3);
                qh[1][k] = vshrq_n_u8(qh[1][k], 2);

                // Build 5-bit values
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

                // Compute dot products
                acc_lo[0] = vdotq_laneq_s32(acc_lo[0], q5_0123_lo, q8_blk0, 0);
                acc_lo[1] = vdotq_laneq_s32(acc_lo[1], q5_0123_lo, q8_blk0, 1);
                acc_lo[2] = vdotq_laneq_s32(acc_lo[2], q5_0123_lo, q8_blk0, 2);
                acc_lo[3] = vdotq_laneq_s32(acc_lo[3], q5_0123_lo, q8_blk0, 3);

                acc_hi[0] = vdotq_laneq_s32(acc_hi[0], q5_0123_hi, q8_blk1, 0);
                acc_hi[1] = vdotq_laneq_s32(acc_hi[1], q5_0123_hi, q8_blk1, 1);
                acc_hi[2] = vdotq_laneq_s32(acc_hi[2], q5_0123_hi, q8_blk1, 2);
                acc_hi[3] = vdotq_laneq_s32(acc_hi[3], q5_0123_hi, q8_blk1, 3);

                acc_lo[4] = vdotq_laneq_s32(acc_lo[4], q5_4567_lo, q8_blk0, 0);
                acc_lo[5] = vdotq_laneq_s32(acc_lo[5], q5_4567_lo, q8_blk0, 1);
                acc_lo[6] = vdotq_laneq_s32(acc_lo[6], q5_4567_lo, q8_blk0, 2);
                acc_lo[7] = vdotq_laneq_s32(acc_lo[7], q5_4567_lo, q8_blk0, 3);

                acc_hi[4] = vdotq_laneq_s32(acc_hi[4], q5_4567_hi, q8_blk1, 0);
                acc_hi[5] = vdotq_laneq_s32(acc_hi[5], q5_4567_hi, q8_blk1, 1);
                acc_hi[6] = vdotq_laneq_s32(acc_hi[6], q5_4567_hi, q8_blk1, 2);
                acc_hi[7] = vdotq_laneq_s32(acc_hi[7], q5_4567_hi, q8_blk1, 3);
            }

            // Apply scales
            let sc_0123_lo = vget_low_s16(q5sb_scales[0]);
            let sc_4567_lo = vget_high_s16(q5sb_scales[0]);
            let sc_0123_hi = vget_low_s16(q5sb_scales[1]);
            let sc_4567_hi = vget_high_s16(q5sb_scales[1]);

            for row in 0..Q8_BLOCKLEN {
                let sumf_0123 = vcvtq_f32_s32(vaddq_s32(
                    vmulq_s32(vmovl_s16(sc_0123_lo), acc_lo[row]),
                    vmulq_s32(vmovl_s16(sc_0123_hi), acc_hi[row]),
                ));
                acc_f32[2 * row] =
                    vfmaq_f32(acc_f32[2 * row], sbd_scale_0123[row], sumf_0123);

                let sumf_4567 = vcvtq_f32_s32(vaddq_s32(
                    vmulq_s32(vmovl_s16(sc_4567_lo), acc_lo[row + 4]),
                    vmulq_s32(vmovl_s16(sc_4567_hi), acc_hi[row + 4]),
                ));
                acc_f32[2 * row + 1] = vfmaq_f32(
                    acc_f32[2 * row + 1],
                    sbd_scale_4567[row],
                    sumf_4567,
                );

                // Bias accumulation
                let bsums_vec_lo = vdup_n_s16(bsums_arr[sb][row * 2]);
                let bsums_vec_hi = vdup_n_s16(bsums_arr[sb][row * 2 + 1]);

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
            }
        }

        // Apply min correction
        for row in 0..Q8_BLOCKLEN {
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
    for i in 0..Q8_BLOCKLEN {
        let row = row_start + i;
        for j in 0..2 {
            let col = col_start + j * 4;
            let offset = row * params.out_features + col;
            vst1q_f32(params.output_ptr.add(offset), acc_f32[2 * i + j]);
        }
    }
}

/// Chunked work function for Q5_K - processes multiple (row_group, col_group) pairs per task
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn gemm_q5_k_8x4_work_fn_chunked(
    task_idx: usize,
    _tid: usize,
    data: *const u8,
) {
    let params = &*(data as *const WorkParamsQ5K_8x4);

    const NCOLS: usize = 8;
    const Q8_BLOCKLEN: usize = 4;
    const ACC_SIZE: usize = 8;

    let total_work = (params.n_tokens / 4) * (params.out_features / NCOLS);
    let start = task_idx * params.chunk_size;
    let end = (start + params.chunk_size).min(total_work);

    for work_idx in start..end {
        let col_group = work_idx % params.n_col_groups;
        let row_group = work_idx / params.n_col_groups;

        let weight_ptr = params.weight_ptr.add(col_group * params.nb);
        let input_ptr = params.input_ptr.add(row_group * params.nb);

        let row_start = row_group * Q8_BLOCKLEN;
        let col_start = col_group * NCOLS;

        let m4b = vdupq_n_u8(0x0f);
        let mone = vdupq_n_u8(1);
        let mtwo = vdupq_n_u8(2);
        const KMASK1: u32 = 0x3f3f3f3f;
        const KMASK2: u32 = 0x0f0f0f0f;
        const KMASK3: u32 = 0x03030303;

        let mut acc_f32: [float32x4_t; ACC_SIZE] = [vdupq_n_f32(0.0); ACC_SIZE];

        for b in 0..params.nb {
            let q5 = &*weight_ptr.add(b);
            let q8 = &*input_ptr.add(b);

            let d_arr: [f32; 8] = [
                fp16_to_fp32(q5.d[0]),
                fp16_to_fp32(q5.d[1]),
                fp16_to_fp32(q5.d[2]),
                fp16_to_fp32(q5.d[3]),
                fp16_to_fp32(q5.d[4]),
                fp16_to_fp32(q5.d[5]),
                fp16_to_fp32(q5.d[6]),
                fp16_to_fp32(q5.d[7]),
            ];
            let dmin_arr: [f32; 8] = [
                fp16_to_fp32(q5.dmin[0]),
                fp16_to_fp32(q5.dmin[1]),
                fp16_to_fp32(q5.dmin[2]),
                fp16_to_fp32(q5.dmin[3]),
                fp16_to_fp32(q5.dmin[4]),
                fp16_to_fp32(q5.dmin[5]),
                fp16_to_fp32(q5.dmin[6]),
                fp16_to_fp32(q5.dmin[7]),
            ];

            let q5_d_0123 = vld1q_f32(d_arr.as_ptr());
            let q5_d_4567 = vld1q_f32(d_arr.as_ptr().add(4));
            let q8_d_0123 = vld1q_f32(q8.d.as_ptr());
            let q5_dmin_0123 = vld1q_f32(dmin_arr.as_ptr());
            let q5_dmin_4567 = vld1q_f32(dmin_arr.as_ptr().add(4));

            let sbd_scale_0123: [float32x4_t; Q8_BLOCKLEN] = [
                vmulq_laneq_f32(q5_d_0123, q8_d_0123, 0),
                vmulq_laneq_f32(q5_d_0123, q8_d_0123, 1),
                vmulq_laneq_f32(q5_d_0123, q8_d_0123, 2),
                vmulq_laneq_f32(q5_d_0123, q8_d_0123, 3),
            ];
            let sbd_scale_4567: [float32x4_t; Q8_BLOCKLEN] = [
                vmulq_laneq_f32(q5_d_4567, q8_d_0123, 0),
                vmulq_laneq_f32(q5_d_4567, q8_d_0123, 1),
                vmulq_laneq_f32(q5_d_4567, q8_d_0123, 2),
                vmulq_laneq_f32(q5_d_4567, q8_d_0123, 3),
            ];
            let sbd_min_0123: [float32x4_t; Q8_BLOCKLEN] = [
                vmulq_laneq_f32(q5_dmin_0123, q8_d_0123, 0),
                vmulq_laneq_f32(q5_dmin_0123, q8_d_0123, 1),
                vmulq_laneq_f32(q5_dmin_0123, q8_d_0123, 2),
                vmulq_laneq_f32(q5_dmin_0123, q8_d_0123, 3),
            ];
            let sbd_min_4567: [float32x4_t; Q8_BLOCKLEN] = [
                vmulq_laneq_f32(q5_dmin_4567, q8_d_0123, 0),
                vmulq_laneq_f32(q5_dmin_4567, q8_d_0123, 1),
                vmulq_laneq_f32(q5_dmin_4567, q8_d_0123, 2),
                vmulq_laneq_f32(q5_dmin_4567, q8_d_0123, 3),
            ];

            let bsums: [int16x8_t; Q8_BLOCKLEN] = [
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
            let mut bsums_arr: [[i16; 8]; QK_K / 64] = [[0; 8]; QK_K / 64];
            for q8_row in 0..Q8_BLOCKLEN {
                let mut tmp: [i16; 8] = [0; 8];
                vst1q_s16(tmp.as_mut_ptr(), bsums[q8_row]);
                for sb in 0..(QK_K / 64) {
                    bsums_arr[sb][q8_row * 2] = tmp[2 * sb];
                    bsums_arr[sb][q8_row * 2 + 1] = tmp[2 * sb + 1];
                }
            }

            let mut bias_acc: [int32x4_t; ACC_SIZE] =
                [vdupq_n_s32(0); ACC_SIZE];

            let mut qh: [[uint8x16_t; 8]; 2] = [[vdupq_n_u8(0); 8]; 2];
            for c in 0..2 {
                for i in 0..8 {
                    qh[c][i] = vld1q_u8(q5.qh.as_ptr().add(i * 32 + 16 * c));
                }
            }

            for sb in 0..(QK_K / 64) {
                let mut acc_lo: [int32x4_t; ACC_SIZE] =
                    [vdupq_n_s32(0); ACC_SIZE];
                let mut acc_hi: [int32x4_t; ACC_SIZE] =
                    [vdupq_n_s32(0); ACC_SIZE];

                let mut q5sb_scales: [int16x8_t; 2] = [vdupq_n_s16(0); 2];
                let mut q5sb_mins: [int16x8_t; 2] = [vdupq_n_s16(0); 2];

                for i in 0..2 {
                    let offset = sb * 24 + i * 12;
                    let mut sm: [u32; 3] = [0, 0, 0];
                    std::ptr::copy_nonoverlapping(
                        q5.scales.as_ptr().add(offset),
                        sm.as_mut_ptr() as *mut u8,
                        12,
                    );

                    let mins_0_3 = sm[1] & KMASK1;
                    let mins_4_7 = ((sm[2] >> 4) & KMASK2)
                        | (((sm[1] >> 6) & KMASK3) << 4);
                    let mins_u32: [u32; 2] = [mins_0_3, mins_4_7];
                    q5sb_mins[i] = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(
                        mins_u32.as_ptr() as *const u8,
                    )));

                    let scales_u32: [u32; 2] = [
                        sm[0] & KMASK1,
                        (sm[2] & KMASK2) | (((sm[0] >> 6) & KMASK3) << 4),
                    ];
                    let mut scales_bytes: [u8; 8] = [0; 8];
                    std::ptr::copy_nonoverlapping(
                        scales_u32.as_ptr() as *const u8,
                        scales_bytes.as_mut_ptr(),
                        8,
                    );
                    q5sb_scales[i] = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(
                        scales_bytes.as_ptr(),
                    )));
                }

                for k in 0..8 {
                    let q8_blk0 =
                        vld1q_s8(q8.qs.as_ptr().add(sb * 256 + k * 16));
                    let q8_blk1 =
                        vld1q_s8(q8.qs.as_ptr().add(sb * 256 + k * 16 + 128));

                    let q5_0123 =
                        vld1q_u8(q5.qs.as_ptr().add(sb * QK_K + 32 * k));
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

                    acc_lo[0] =
                        vdotq_laneq_s32(acc_lo[0], q5_0123_lo, q8_blk0, 0);
                    acc_lo[1] =
                        vdotq_laneq_s32(acc_lo[1], q5_0123_lo, q8_blk0, 1);
                    acc_lo[2] =
                        vdotq_laneq_s32(acc_lo[2], q5_0123_lo, q8_blk0, 2);
                    acc_lo[3] =
                        vdotq_laneq_s32(acc_lo[3], q5_0123_lo, q8_blk0, 3);

                    acc_hi[0] =
                        vdotq_laneq_s32(acc_hi[0], q5_0123_hi, q8_blk1, 0);
                    acc_hi[1] =
                        vdotq_laneq_s32(acc_hi[1], q5_0123_hi, q8_blk1, 1);
                    acc_hi[2] =
                        vdotq_laneq_s32(acc_hi[2], q5_0123_hi, q8_blk1, 2);
                    acc_hi[3] =
                        vdotq_laneq_s32(acc_hi[3], q5_0123_hi, q8_blk1, 3);

                    acc_lo[4] =
                        vdotq_laneq_s32(acc_lo[4], q5_4567_lo, q8_blk0, 0);
                    acc_lo[5] =
                        vdotq_laneq_s32(acc_lo[5], q5_4567_lo, q8_blk0, 1);
                    acc_lo[6] =
                        vdotq_laneq_s32(acc_lo[6], q5_4567_lo, q8_blk0, 2);
                    acc_lo[7] =
                        vdotq_laneq_s32(acc_lo[7], q5_4567_lo, q8_blk0, 3);

                    acc_hi[4] =
                        vdotq_laneq_s32(acc_hi[4], q5_4567_hi, q8_blk1, 0);
                    acc_hi[5] =
                        vdotq_laneq_s32(acc_hi[5], q5_4567_hi, q8_blk1, 1);
                    acc_hi[6] =
                        vdotq_laneq_s32(acc_hi[6], q5_4567_hi, q8_blk1, 2);
                    acc_hi[7] =
                        vdotq_laneq_s32(acc_hi[7], q5_4567_hi, q8_blk1, 3);
                }

                let sc_0123_lo = vget_low_s16(q5sb_scales[0]);
                let sc_4567_lo = vget_high_s16(q5sb_scales[0]);
                let sc_0123_hi = vget_low_s16(q5sb_scales[1]);
                let sc_4567_hi = vget_high_s16(q5sb_scales[1]);

                for row in 0..Q8_BLOCKLEN {
                    let sumf_0123 = vcvtq_f32_s32(vaddq_s32(
                        vmulq_s32(vmovl_s16(sc_0123_lo), acc_lo[row]),
                        vmulq_s32(vmovl_s16(sc_0123_hi), acc_hi[row]),
                    ));
                    acc_f32[2 * row] = vfmaq_f32(
                        acc_f32[2 * row],
                        sbd_scale_0123[row],
                        sumf_0123,
                    );

                    let sumf_4567 = vcvtq_f32_s32(vaddq_s32(
                        vmulq_s32(vmovl_s16(sc_4567_lo), acc_lo[row + 4]),
                        vmulq_s32(vmovl_s16(sc_4567_hi), acc_hi[row + 4]),
                    ));
                    acc_f32[2 * row + 1] = vfmaq_f32(
                        acc_f32[2 * row + 1],
                        sbd_scale_4567[row],
                        sumf_4567,
                    );

                    let bsums_vec_lo = vdup_n_s16(bsums_arr[sb][row * 2]);
                    let bsums_vec_hi = vdup_n_s16(bsums_arr[sb][row * 2 + 1]);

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
                }
            }

            for row in 0..Q8_BLOCKLEN {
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

        for i in 0..Q8_BLOCKLEN {
            let row = row_start + i;
            for j in 0..2 {
                let col = col_start + j * 4;
                let offset = row * params.out_features + col;
                vst1q_f32(params.output_ptr.add(offset), acc_f32[2 * i + j]);
            }
        }
    }
}

/// Q5_K 8x4 GEMM chunk function - single-threaded, processes a chunk of the matrix
/// Follows reference's external parallelization pattern
///
/// Parameters:
/// - `weight`: Interleaved weight matrix (out_features/8 × nb blocks of BlockQ5_Kx8)
/// - `input`: Interleaved input matrix (n_tokens/4 × nb blocks of BlockQ8_Kx4)
/// - `output`: Output matrix (n_tokens × out_features)
/// - `out_features`: Total output features (columns)
/// - `in_features`: Total input features (K dimension)
/// - `nr`: Number of token rows to process (must be multiple of 4)
/// - `nc`: Number of columns to process (must be multiple of 8)
/// - `token_offset`: Starting token index (must be multiple of 4)
/// - `col_offset`: Starting column index (must be multiple of 8)
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemm_q5_k_8x4_q8_k_chunk(
    weight: &[BlockQ5_Kx8],
    input: &[BlockQ8_Kx4],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    nr: usize,
    nc: usize,
    token_offset: usize,
    col_offset: usize,
) {
    debug_assert!(nr % 4 == 0, "nr must be multiple of 4");
    debug_assert!(nc % 8 == 0, "nc must be multiple of 8");
    debug_assert!(token_offset % 4 == 0, "token_offset must be multiple of 4");
    debug_assert!(col_offset % 8 == 0, "col_offset must be multiple of 8");

    const NCOLS: usize = 8;
    const Q8_BLOCKLEN: usize = 4;

    let nb = in_features / QK_K;
    let n_row_groups = nr / 4;
    let n_col_groups = nc / NCOLS;

    let m4b = vdupq_n_u8(0x0f);
    let mone = vdupq_n_u8(1);
    let mtwo = vdupq_n_u8(2);
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    // Iterate over row groups (4 tokens each)
    for row_group in 0..n_row_groups {
        let row_start = token_offset + row_group * Q8_BLOCKLEN;
        let input_ptr = input.as_ptr().add((token_offset / 4 + row_group) * nb);

        // Iterate over column groups (8 columns each)
        for col_group in 0..n_col_groups {
            let col_start = col_offset + col_group * NCOLS;
            let weight_ptr =
                weight.as_ptr().add((col_offset / 8 + col_group) * nb);

            // Accumulators for 4 tokens × 8 columns
            // Layout: acc_f32[2 * tok + col_group] where col_group is 0 or 1
            let mut acc_f32: [float32x4_t; 8] = [
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
            ];

            // Process K dimension
            for b in 0..nb {
                let q5 = &*weight_ptr.add(b);
                let q8 = &*input_ptr.add(b);

                // Load scales and mins
                let d_arr: [f32; 8] = [
                    fp16_to_fp32(q5.d[0]),
                    fp16_to_fp32(q5.d[1]),
                    fp16_to_fp32(q5.d[2]),
                    fp16_to_fp32(q5.d[3]),
                    fp16_to_fp32(q5.d[4]),
                    fp16_to_fp32(q5.d[5]),
                    fp16_to_fp32(q5.d[6]),
                    fp16_to_fp32(q5.d[7]),
                ];
                let dmin_arr: [f32; 8] = [
                    fp16_to_fp32(q5.dmin[0]),
                    fp16_to_fp32(q5.dmin[1]),
                    fp16_to_fp32(q5.dmin[2]),
                    fp16_to_fp32(q5.dmin[3]),
                    fp16_to_fp32(q5.dmin[4]),
                    fp16_to_fp32(q5.dmin[5]),
                    fp16_to_fp32(q5.dmin[6]),
                    fp16_to_fp32(q5.dmin[7]),
                ];

                let q5_d_0123 = vld1q_f32(d_arr.as_ptr());
                let q5_d_4567 = vld1q_f32(d_arr.as_ptr().add(4));
                let q8_d_0123 = vld1q_f32(q8.d.as_ptr());
                let q5_dmin_0123 = vld1q_f32(dmin_arr.as_ptr());
                let q5_dmin_4567 = vld1q_f32(dmin_arr.as_ptr().add(4));

                // Precompute scale and min multipliers
                let sbd_scale_0123: [float32x4_t; Q8_BLOCKLEN] = [
                    vmulq_laneq_f32(q5_d_0123, q8_d_0123, 0),
                    vmulq_laneq_f32(q5_d_0123, q8_d_0123, 1),
                    vmulq_laneq_f32(q5_d_0123, q8_d_0123, 2),
                    vmulq_laneq_f32(q5_d_0123, q8_d_0123, 3),
                ];
                let sbd_scale_4567: [float32x4_t; Q8_BLOCKLEN] = [
                    vmulq_laneq_f32(q5_d_4567, q8_d_0123, 0),
                    vmulq_laneq_f32(q5_d_4567, q8_d_0123, 1),
                    vmulq_laneq_f32(q5_d_4567, q8_d_0123, 2),
                    vmulq_laneq_f32(q5_d_4567, q8_d_0123, 3),
                ];
                let sbd_min_0123: [float32x4_t; Q8_BLOCKLEN] = [
                    vmulq_laneq_f32(q5_dmin_0123, q8_d_0123, 0),
                    vmulq_laneq_f32(q5_dmin_0123, q8_d_0123, 1),
                    vmulq_laneq_f32(q5_dmin_0123, q8_d_0123, 2),
                    vmulq_laneq_f32(q5_dmin_0123, q8_d_0123, 3),
                ];
                let sbd_min_4567: [float32x4_t; Q8_BLOCKLEN] = [
                    vmulq_laneq_f32(q5_dmin_4567, q8_d_0123, 0),
                    vmulq_laneq_f32(q5_dmin_4567, q8_d_0123, 1),
                    vmulq_laneq_f32(q5_dmin_4567, q8_d_0123, 2),
                    vmulq_laneq_f32(q5_dmin_4567, q8_d_0123, 3),
                ];

                // Precompute bsums
                let bsums: [int16x8_t; Q8_BLOCKLEN] = [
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
                let mut bsums_arr: [[i16; 8]; QK_K / 64] = [[0; 8]; QK_K / 64];
                for q8_row in 0..Q8_BLOCKLEN {
                    vst1q_s16(bsums_arr[q8_row].as_mut_ptr(), bsums[q8_row]);
                }

                let mut bias_acc: [int32x4_t; 8] = [
                    vdupq_n_s32(0),
                    vdupq_n_s32(0),
                    vdupq_n_s32(0),
                    vdupq_n_s32(0),
                    vdupq_n_s32(0),
                    vdupq_n_s32(0),
                    vdupq_n_s32(0),
                    vdupq_n_s32(0),
                ];

                // Load high bits for 5-bit values
                let mut qh: [[uint8x16_t; 8]; 2] = [[vdupq_n_u8(0); 8]; 2];
                for c in 0..2 {
                    for i in 0..8 {
                        qh[c][i] =
                            vld1q_u8(q5.qh.as_ptr().add(i * 32 + 16 * c));
                    }
                }

                // Process sub-blocks
                for sb in 0..(QK_K / 64) {
                    let mut acc_lo: [int32x4_t; 8] = [
                        vdupq_n_s32(0),
                        vdupq_n_s32(0),
                        vdupq_n_s32(0),
                        vdupq_n_s32(0),
                        vdupq_n_s32(0),
                        vdupq_n_s32(0),
                        vdupq_n_s32(0),
                        vdupq_n_s32(0),
                    ];
                    let mut acc_hi: [int32x4_t; 8] = [
                        vdupq_n_s32(0),
                        vdupq_n_s32(0),
                        vdupq_n_s32(0),
                        vdupq_n_s32(0),
                        vdupq_n_s32(0),
                        vdupq_n_s32(0),
                        vdupq_n_s32(0),
                        vdupq_n_s32(0),
                    ];

                    // Decode scales and mins
                    let mut q5sb_scales: [int16x8_t; 2] = [vdupq_n_s16(0); 2];
                    let mut q5sb_mins: [int16x8_t; 2] = [vdupq_n_s16(0); 2];
                    for i in 0..2 {
                        let mut aux_q5sb: [i8; 8] = [0; 8];
                        decode_scales_mins(
                            q5.scales.as_ptr().add(sb * 24 + i * 12),
                            &mut q5sb_mins[i],
                            &mut aux_q5sb,
                        );
                        q5sb_scales[i] = vmovl_s8(vld1_s8(aux_q5sb.as_ptr()));
                    }

                    // Main compute loop
                    for k in 0..8 {
                        let q8_blk0 =
                            vld1q_s8(q8.qs.as_ptr().add(sb * 256 + 16 * k));
                        let q8_blk1 = vld1q_s8(
                            q8.qs.as_ptr().add(sb * 256 + 16 * k + 128),
                        );

                        let q5_0123 =
                            vld1q_u8(q5.qs.as_ptr().add(sb * QK_K + 32 * k));
                        let q5_4567 = vld1q_u8(
                            q5.qs.as_ptr().add(sb * QK_K + 32 * k + 16),
                        );

                        let hbit_lo_0123 = vandq_u8(qh[0][k], mone);
                        let hbit_hi_0123 =
                            vshlq_n_u8(vandq_u8(qh[0][k], mtwo), 3);
                        qh[0][k] = vshrq_n_u8(qh[0][k], 2);
                        let hbit_lo_4567 = vandq_u8(qh[1][k], mone);
                        let hbit_hi_4567 =
                            vshlq_n_u8(vandq_u8(qh[1][k], mtwo), 3);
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

                        // Accumulate for columns 0-3 (unrolled for vdotq_laneq_s32 const lane)
                        acc_lo[0] =
                            vdotq_laneq_s32(acc_lo[0], q5_0123_lo, q8_blk0, 0);
                        acc_hi[0] =
                            vdotq_laneq_s32(acc_hi[0], q5_0123_hi, q8_blk1, 0);
                        acc_lo[1] =
                            vdotq_laneq_s32(acc_lo[1], q5_0123_lo, q8_blk0, 1);
                        acc_hi[1] =
                            vdotq_laneq_s32(acc_hi[1], q5_0123_hi, q8_blk1, 1);
                        acc_lo[2] =
                            vdotq_laneq_s32(acc_lo[2], q5_0123_lo, q8_blk0, 2);
                        acc_hi[2] =
                            vdotq_laneq_s32(acc_hi[2], q5_0123_hi, q8_blk1, 2);
                        acc_lo[3] =
                            vdotq_laneq_s32(acc_lo[3], q5_0123_lo, q8_blk0, 3);
                        acc_hi[3] =
                            vdotq_laneq_s32(acc_hi[3], q5_0123_hi, q8_blk1, 3);

                        let q5_4567_lo = vreinterpretq_s8_u8(vsliq_n_u8(
                            vandq_u8(q5_4567, m4b),
                            hbit_lo_4567,
                            4,
                        ));
                        let q5_4567_hi = vreinterpretq_s8_u8(vorrq_u8(
                            vshrq_n_u8(q5_4567, 4),
                            hbit_hi_4567,
                        ));

                        // Accumulate for columns 4-7 (unrolled)
                        acc_lo[4] =
                            vdotq_laneq_s32(acc_lo[4], q5_4567_lo, q8_blk0, 0);
                        acc_hi[4] =
                            vdotq_laneq_s32(acc_hi[4], q5_4567_hi, q8_blk1, 0);
                        acc_lo[5] =
                            vdotq_laneq_s32(acc_lo[5], q5_4567_lo, q8_blk0, 1);
                        acc_hi[5] =
                            vdotq_laneq_s32(acc_hi[5], q5_4567_hi, q8_blk1, 1);
                        acc_lo[6] =
                            vdotq_laneq_s32(acc_lo[6], q5_4567_lo, q8_blk0, 2);
                        acc_hi[6] =
                            vdotq_laneq_s32(acc_hi[6], q5_4567_hi, q8_blk1, 2);
                        acc_lo[7] =
                            vdotq_laneq_s32(acc_lo[7], q5_4567_lo, q8_blk0, 3);
                        acc_hi[7] =
                            vdotq_laneq_s32(acc_hi[7], q5_4567_hi, q8_blk1, 3);
                    }

                    // Apply scales
                    let sc_0123_lo = vget_low_s16(q5sb_scales[0]);
                    let sc_4567_lo = vget_high_s16(q5sb_scales[0]);
                    let sc_0123_hi = vget_low_s16(q5sb_scales[1]);
                    let sc_4567_hi = vget_high_s16(q5sb_scales[1]);

                    for row in 0..Q8_BLOCKLEN {
                        let sumf_0123 = vcvtq_f32_s32(vaddq_s32(
                            vmulq_s32(vmovl_s16(sc_0123_lo), acc_lo[row]),
                            vmulq_s32(vmovl_s16(sc_0123_hi), acc_hi[row]),
                        ));
                        acc_f32[2 * row] = vfmaq_f32(
                            acc_f32[2 * row],
                            sbd_scale_0123[row],
                            sumf_0123,
                        );

                        let sumf_4567 = vcvtq_f32_s32(vaddq_s32(
                            vmulq_s32(vmovl_s16(sc_4567_lo), acc_lo[row + 4]),
                            vmulq_s32(vmovl_s16(sc_4567_hi), acc_hi[row + 4]),
                        ));
                        acc_f32[2 * row + 1] = vfmaq_f32(
                            acc_f32[2 * row + 1],
                            sbd_scale_4567[row],
                            sumf_4567,
                        );

                        // Bias accumulation
                        let bsums_vec_lo = vdup_n_s16(bsums_arr[sb][row * 2]);
                        let bsums_vec_hi =
                            vdup_n_s16(bsums_arr[sb][row * 2 + 1]);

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
                    }
                }

                // Apply min correction
                for row in 0..Q8_BLOCKLEN {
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
            for i in 0..Q8_BLOCKLEN {
                let row = row_start + i;
                for j in 0..2 {
                    let col = col_start + j * 4;
                    let offset = row * out_features + col;
                    vst1q_f32(
                        output.as_mut_ptr().add(offset),
                        acc_f32[2 * i + j],
                    );
                }
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemm_q5_k_8x4_q8_k_chunk(
    _weight: &[BlockQ5_Kx8],
    _input: &[BlockQ8_Kx4],
    _output: &mut [f32],
    _out_features: usize,
    _in_features: usize,
    _nr: usize,
    _nc: usize,
    _token_offset: usize,
    _col_offset: usize,
) {
    unimplemented!("Interleaved GEMM requires aarch64 with DOTPROD");
}

/// Work parameters for external parallelization (chunk-based)
#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct WorkParamsQ5KChunk {
    weight_ptr: *const BlockQ5_Kx8,
    input_ptr: *const BlockQ8_Kx4,
    output_ptr: *mut f32,
    out_features: usize,
    in_features: usize,
    n_tokens: usize,
    // Chunk parameters
    chunk_size_cols: usize, // Number of columns per chunk (multiple of 8)
}

/// Work function for chunk-based parallelization
/// Each task processes all tokens for a chunk of columns
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn gemm_q5_k_8x4_chunk_work_fn(
    task_idx: usize,
    _tid: usize,
    data: *const u8,
) {
    let params = &*(data as *const WorkParamsQ5KChunk);

    let col_start = task_idx * params.chunk_size_cols;
    let col_end = (col_start + params.chunk_size_cols).min(params.out_features);
    let nc = col_end - col_start;

    if nc == 0 {
        return;
    }

    // Process all tokens for this column chunk
    gemm_q5_k_8x4_q8_k_chunk(
        std::slice::from_raw_parts(
            params.weight_ptr,
            params.out_features / 8 * (params.in_features / QK_K),
        ),
        std::slice::from_raw_parts(
            params.input_ptr,
            params.n_tokens / 4 * (params.in_features / QK_K),
        ),
        std::slice::from_raw_parts_mut(
            params.output_ptr,
            params.n_tokens * params.out_features,
        ),
        params.out_features,
        params.in_features,
        params.n_tokens,
        nc,
        0,         // token_offset: process all tokens
        col_start, // col_offset: start at this column
    );
}

/// Work parameters for Q6_K 8x4 GEMM
#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct WorkParamsQ6K_8x4 {
    weight_ptr: *const BlockQ6_Kx8,
    input_ptr: *const BlockQ8_Kx4,
    output_ptr: *mut f32,
    nb: usize,
    out_features: usize,
    n_tokens: usize,
    chunk_size: usize,
    n_col_groups: usize,
}

/// Q6_K 8x4 GEMM work function using SIMD (NEON DOTPROD)
/// Based on reference's ggml_gemm_q6_K_8x4_q8_K implementation
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[target_feature(enable = "dotprod")]
unsafe fn gemm_q6_k_8x4_work_fn_simd(
    task_idx: usize,
    _tid: usize,
    data: *const u8,
) {
    use std::arch::aarch64::*;

    let params = &*(data as *const WorkParamsQ6K_8x4);

    const Q8_K_BLOCKLEN: usize = 4;
    const NCOLS: usize = 8;
    const ACC_SIZE: usize = Q8_K_BLOCKLEN * 2;

    let n_col_groups = params.out_features / NCOLS;
    let col_group = task_idx % n_col_groups;
    let row_group = task_idx / n_col_groups;

    let weight_ptr = params.weight_ptr.add(col_group * params.nb);
    let input_ptr = params.input_ptr.add(row_group * params.nb);

    let row_start = row_group * Q8_K_BLOCKLEN;
    let col_start = col_group * NCOLS;

    let m4b: uint8x16_t = vdupq_n_u8(0x0f);
    let mask_lo: uint8x16_t = vdupq_n_u8(0x03);
    let mask_hi: uint8x16_t = vdupq_n_u8(0x30);
    let m32s: int8x16_t = vdupq_n_s8(32);

    let zero_f32: float32x4_t = vdupq_n_f32(0.0);
    let mut acc_f32: [float32x4_t; ACC_SIZE] = [zero_f32; ACC_SIZE];

    for b in 0..params.nb {
        let q6 = &*weight_ptr.add(b);
        let q8 = &*input_ptr.add(b);

        // Load d values
        let d_vals: [f32; 8] = [
            fp16_to_fp32(q6.d[0]),
            fp16_to_fp32(q6.d[1]),
            fp16_to_fp32(q6.d[2]),
            fp16_to_fp32(q6.d[3]),
            fp16_to_fp32(q6.d[4]),
            fp16_to_fp32(q6.d[5]),
            fp16_to_fp32(q6.d[6]),
            fp16_to_fp32(q6.d[7]),
        ];
        let q6_d_0123: float32x4_t = vld1q_f32(d_vals.as_ptr());
        let q6_d_4567: float32x4_t = vld1q_f32(d_vals.as_ptr().add(4));
        let q8_d_0123: float32x4_t = vld1q_f32(q8.d.as_ptr());

        // Compute scales with d multiplication - manually unrolled
        let mut sbd_scale_0123: [float32x4_t; 4] = [zero_f32; 4];
        let mut sbd_scale_4567: [float32x4_t; 4] = [zero_f32; 4];

        sbd_scale_0123[0] = vmulq_laneq_f32(q6_d_0123, q8_d_0123, 0);
        sbd_scale_4567[0] = vmulq_laneq_f32(q6_d_4567, q8_d_0123, 0);
        sbd_scale_0123[1] = vmulq_laneq_f32(q6_d_0123, q8_d_0123, 1);
        sbd_scale_4567[1] = vmulq_laneq_f32(q6_d_4567, q8_d_0123, 1);
        sbd_scale_0123[2] = vmulq_laneq_f32(q6_d_0123, q8_d_0123, 2);
        sbd_scale_4567[2] = vmulq_laneq_f32(q6_d_4567, q8_d_0123, 2);
        sbd_scale_0123[3] = vmulq_laneq_f32(q6_d_0123, q8_d_0123, 3);
        sbd_scale_4567[3] = vmulq_laneq_f32(q6_d_4567, q8_d_0123, 3);

        // Load scales (i8 -> i16)
        let mut q6_scales: [i16; 128] = [0; 128];
        for i in 0..16 {
            let scales: int8x8_t = vld1_s8(q6.scales.as_ptr().add(i * 8));
            vst1q_s16(q6_scales.as_mut_ptr().add(i * 8), vmovl_s8(scales));
        }

        let zero_s32: int32x4_t = vdupq_n_s32(0);
        let mut acc_s32: [int32x4_t; ACC_SIZE] = [zero_s32; ACC_SIZE];

        for half in 0..2 {
            let ql_base = q6.ql.as_ptr().add(half * 512);
            let qh_base = q6.qh.as_ptr().add(half * 256);

            for sb in 0..4 {
                let mut acc_lo: [int32x4_t; ACC_SIZE] = [zero_s32; ACC_SIZE];
                let mut acc_hi: [int32x4_t; ACC_SIZE] = [zero_s32; ACC_SIZE];

                let q8_base_l = q8.qs.as_ptr().add(half * 512 + sb * 64);
                let q8_base_h = q8.qs.as_ptr().add(half * 512 + 256 + sb * 64);

                let zero_s8: int8x16_t = vdupq_n_s8(0);
                let mut q8_l: [int8x16_t; 4] = [zero_s8; 4];
                let mut q8_h: [int8x16_t; 4] = [zero_s8; 4];
                for k in 0..4 {
                    q8_l[k] = vld1q_s8(q8_base_l.add(k * 16));
                    q8_h[k] = vld1q_s8(q8_base_h.add(k * 16));
                }

                let ql_off_base = sb * 128;
                let qh_off_base = ql_off_base & 255;

                let zero_u8: uint8x16_t = vdupq_n_u8(0);
                let mut q6_ql_0123: [uint8x16_t; 4] = [zero_u8; 4];
                let mut q6_ql_4567: [uint8x16_t; 4] = [zero_u8; 4];
                let mut q6_qh_0123: [uint8x16_t; 4] = [zero_u8; 4];
                let mut q6_qh_4567: [uint8x16_t; 4] = [zero_u8; 4];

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

                    // Manually unrolled dot product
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

                // Apply scales INSIDE the sub-block loop (following reference)
                // scale_idx_l = half * 8 + sb, scale_idx_h = half * 8 + sb + 4
                // col_groups = 2 (columns 0-3 and 4-7)
                let scale_idx_l = half * 8 + sb;
                let scale_idx_h = half * 8 + sb + 4;

                // For g=0 (columns 0-3): acc_offset = 0, so acc_lo[0..3], acc_hi[0..3]
                // For g=1 (columns 4-7): acc_offset = 4, so acc_lo[4..7], acc_hi[4..7]
                // idx = row * 2 + g, so for g=0: idx=0,2,4,6, for g=1: idx=1,3,5,7
                let scales_l16_g0: int16x4_t =
                    vld1_s16(q6_scales.as_ptr().add(scale_idx_l * 8));
                let scales_h16_g0: int16x4_t =
                    vld1_s16(q6_scales.as_ptr().add(scale_idx_h * 8));
                let scale_vec_l_g0: int32x4_t = vmovl_s16(scales_l16_g0);
                let scale_vec_h_g0: int32x4_t = vmovl_s16(scales_h16_g0);

                for row in 0..4 {
                    let idx = row * 2; // row * 2 + 0 for g=0
                    acc_s32[idx] =
                        vmlaq_s32(acc_s32[idx], acc_lo[row], scale_vec_l_g0);
                    acc_s32[idx] =
                        vmlaq_s32(acc_s32[idx], acc_hi[row], scale_vec_h_g0);
                }

                let scales_l16_g1: int16x4_t =
                    vld1_s16(q6_scales.as_ptr().add(scale_idx_l * 8 + 4));
                let scales_h16_g1: int16x4_t =
                    vld1_s16(q6_scales.as_ptr().add(scale_idx_h * 8 + 4));
                let scale_vec_l_g1: int32x4_t = vmovl_s16(scales_l16_g1);
                let scale_vec_h_g1: int32x4_t = vmovl_s16(scales_h16_g1);

                for row in 0..4 {
                    let idx = row * 2 + 1; // row * 2 + 1 for g=1
                    acc_s32[idx] = vmlaq_s32(
                        acc_s32[idx],
                        acc_lo[row + 4],
                        scale_vec_l_g1,
                    );
                    acc_s32[idx] = vmlaq_s32(
                        acc_s32[idx],
                        acc_hi[row + 4],
                        scale_vec_h_g1,
                    );
                }
            }
        }

        // Apply superblock scales (d * d)
        // idx0 = 2 * row for columns 0-3, idx1 = 2 * row + 1 for columns 4-7
        for row in 0..4 {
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

    // Store results - manually unrolled to satisfy const lane requirement
    // For row i: acc_f32[2*i + 0] = columns 0-3, acc_f32[2*i + 1] = columns 4-7
    let out = params.output_ptr;
    let of = params.out_features;

    // m = 0: acc_f32[0] for cols 0-3, acc_f32[1] for cols 4-7
    *out.add((row_start + 0) * of + col_start + 0) =
        vgetq_lane_f32(acc_f32[0], 0);
    *out.add((row_start + 0) * of + col_start + 1) =
        vgetq_lane_f32(acc_f32[0], 1);
    *out.add((row_start + 0) * of + col_start + 2) =
        vgetq_lane_f32(acc_f32[0], 2);
    *out.add((row_start + 0) * of + col_start + 3) =
        vgetq_lane_f32(acc_f32[0], 3);
    *out.add((row_start + 0) * of + col_start + 4) =
        vgetq_lane_f32(acc_f32[1], 0);
    *out.add((row_start + 0) * of + col_start + 5) =
        vgetq_lane_f32(acc_f32[1], 1);
    *out.add((row_start + 0) * of + col_start + 6) =
        vgetq_lane_f32(acc_f32[1], 2);
    *out.add((row_start + 0) * of + col_start + 7) =
        vgetq_lane_f32(acc_f32[1], 3);
    // m = 1: acc_f32[2] for cols 0-3, acc_f32[3] for cols 4-7
    *out.add((row_start + 1) * of + col_start + 0) =
        vgetq_lane_f32(acc_f32[2], 0);
    *out.add((row_start + 1) * of + col_start + 1) =
        vgetq_lane_f32(acc_f32[2], 1);
    *out.add((row_start + 1) * of + col_start + 2) =
        vgetq_lane_f32(acc_f32[2], 2);
    *out.add((row_start + 1) * of + col_start + 3) =
        vgetq_lane_f32(acc_f32[2], 3);
    *out.add((row_start + 1) * of + col_start + 4) =
        vgetq_lane_f32(acc_f32[3], 0);
    *out.add((row_start + 1) * of + col_start + 5) =
        vgetq_lane_f32(acc_f32[3], 1);
    *out.add((row_start + 1) * of + col_start + 6) =
        vgetq_lane_f32(acc_f32[3], 2);
    *out.add((row_start + 1) * of + col_start + 7) =
        vgetq_lane_f32(acc_f32[3], 3);
    // m = 2: acc_f32[4] for cols 0-3, acc_f32[5] for cols 4-7
    *out.add((row_start + 2) * of + col_start + 0) =
        vgetq_lane_f32(acc_f32[4], 0);
    *out.add((row_start + 2) * of + col_start + 1) =
        vgetq_lane_f32(acc_f32[4], 1);
    *out.add((row_start + 2) * of + col_start + 2) =
        vgetq_lane_f32(acc_f32[4], 2);
    *out.add((row_start + 2) * of + col_start + 3) =
        vgetq_lane_f32(acc_f32[4], 3);
    *out.add((row_start + 2) * of + col_start + 4) =
        vgetq_lane_f32(acc_f32[5], 0);
    *out.add((row_start + 2) * of + col_start + 5) =
        vgetq_lane_f32(acc_f32[5], 1);
    *out.add((row_start + 2) * of + col_start + 6) =
        vgetq_lane_f32(acc_f32[5], 2);
    *out.add((row_start + 2) * of + col_start + 7) =
        vgetq_lane_f32(acc_f32[5], 3);
    // m = 3: acc_f32[6] for cols 0-3, acc_f32[7] for cols 4-7
    *out.add((row_start + 3) * of + col_start + 0) =
        vgetq_lane_f32(acc_f32[6], 0);
    *out.add((row_start + 3) * of + col_start + 1) =
        vgetq_lane_f32(acc_f32[6], 1);
    *out.add((row_start + 3) * of + col_start + 2) =
        vgetq_lane_f32(acc_f32[6], 2);
    *out.add((row_start + 3) * of + col_start + 3) =
        vgetq_lane_f32(acc_f32[6], 3);
    *out.add((row_start + 3) * of + col_start + 4) =
        vgetq_lane_f32(acc_f32[7], 0);
    *out.add((row_start + 3) * of + col_start + 5) =
        vgetq_lane_f32(acc_f32[7], 1);
    *out.add((row_start + 3) * of + col_start + 6) =
        vgetq_lane_f32(acc_f32[7], 2);
    *out.add((row_start + 3) * of + col_start + 7) =
        vgetq_lane_f32(acc_f32[7], 3);
}

/// Fallback scalar implementation
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn gemm_q6_k_8x4_work_fn(task_idx: usize, _tid: usize, data: *const u8) {
    gemm_q6_k_8x4_work_fn_simd(task_idx, _tid, data);
}

/// Q6_K 8x4 GEMM (blocklen=4)
#[cfg(target_arch = "aarch64")]
pub unsafe fn gemm_q6_k_8x4_q8_k_x4(
    weight: &[BlockQ6_Kx8],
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
    let n_row_groups = n_tokens / 4;
    let n_col_groups = out_features / 8;

    // Use coarser chunking
    let total_work = n_row_groups * n_col_groups;
    let target_chunks = n_threads * 4;
    let chunk_size = if total_work <= target_chunks {
        1
    } else {
        (total_work + target_chunks - 1) / target_chunks
    };
    let n_chunks = (total_work + chunk_size - 1) / chunk_size;

    let params = WorkParamsQ6K_8x4 {
        weight_ptr: weight.as_ptr(),
        input_ptr: input.as_ptr(),
        output_ptr: output.as_mut_ptr(),
        nb,
        out_features,
        n_tokens,
        chunk_size,
        n_col_groups,
    };

    crate::backend::thread_pool::parallel_stealing_raw(
        n_chunks,
        n_threads,
        gemm_q6_k_8x4_work_fn_chunked,
        &params as *const _ as *const u8,
    );
}

/// Chunked work function for Q6_K - processes multiple (row_group, col_group) pairs per task
/// SIMD implementation based on reference's ggml_gemm_q6_K_8x4_q8_K
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[target_feature(enable = "dotprod")]
unsafe fn gemm_q6_k_8x4_work_fn_chunked(
    task_idx: usize,
    _tid: usize,
    data: *const u8,
) {
    use std::arch::aarch64::*;

    let params = &*(data as *const WorkParamsQ6K_8x4);

    const Q8_K_BLOCKLEN: usize = 4;
    const NCOLS: usize = 8;
    const ACC_SIZE: usize = Q8_K_BLOCKLEN * 2;

    let total_work = (params.n_tokens / 4) * (params.out_features / NCOLS);
    let start = task_idx * params.chunk_size;
    let end = (start + params.chunk_size).min(total_work);

    let m4b: uint8x16_t = vdupq_n_u8(0x0f);
    let mask_lo: uint8x16_t = vdupq_n_u8(0x03);
    let mask_hi: uint8x16_t = vdupq_n_u8(0x30);
    let m32s: int8x16_t = vdupq_n_s8(32);
    let zero_f32: float32x4_t = vdupq_n_f32(0.0);
    let zero_s32: int32x4_t = vdupq_n_s32(0);

    for work_idx in start..end {
        let col_group = work_idx % params.n_col_groups;
        let row_group = work_idx / params.n_col_groups;

        let weight_ptr = params.weight_ptr.add(col_group * params.nb);
        let input_ptr = params.input_ptr.add(row_group * params.nb);

        let row_start = row_group * Q8_K_BLOCKLEN;
        let col_start = col_group * NCOLS;

        let mut acc_f32: [float32x4_t; ACC_SIZE] = [zero_f32; ACC_SIZE];

        for b in 0..params.nb {
            let q6 = &*weight_ptr.add(b);
            let q8 = &*input_ptr.add(b);

            // Load d values
            let d_vals: [f32; 8] = [
                fp16_to_fp32(q6.d[0]),
                fp16_to_fp32(q6.d[1]),
                fp16_to_fp32(q6.d[2]),
                fp16_to_fp32(q6.d[3]),
                fp16_to_fp32(q6.d[4]),
                fp16_to_fp32(q6.d[5]),
                fp16_to_fp32(q6.d[6]),
                fp16_to_fp32(q6.d[7]),
            ];
            let q6_d_0123: float32x4_t = vld1q_f32(d_vals.as_ptr());
            let q6_d_4567: float32x4_t = vld1q_f32(d_vals.as_ptr().add(4));
            let q8_d_0123: float32x4_t = vld1q_f32(q8.d.as_ptr());

            // Compute scales with d multiplication
            let sbd_scale_0123: [float32x4_t; 4] = [
                vmulq_laneq_f32(q6_d_0123, q8_d_0123, 0),
                vmulq_laneq_f32(q6_d_0123, q8_d_0123, 1),
                vmulq_laneq_f32(q6_d_0123, q8_d_0123, 2),
                vmulq_laneq_f32(q6_d_0123, q8_d_0123, 3),
            ];
            let sbd_scale_4567: [float32x4_t; 4] = [
                vmulq_laneq_f32(q6_d_4567, q8_d_0123, 0),
                vmulq_laneq_f32(q6_d_4567, q8_d_0123, 1),
                vmulq_laneq_f32(q6_d_4567, q8_d_0123, 2),
                vmulq_laneq_f32(q6_d_4567, q8_d_0123, 3),
            ];

            // Load scales (i8 -> i16)
            let mut q6_scales: [i16; 128] = [0; 128];
            for i in 0..16 {
                let scales: int8x8_t = vld1_s8(q6.scales.as_ptr().add(i * 8));
                vst1q_s16(q6_scales.as_mut_ptr().add(i * 8), vmovl_s8(scales));
            }

            let mut acc_s32: [int32x4_t; ACC_SIZE] = [zero_s32; ACC_SIZE];

            for half in 0..2 {
                let ql_base = q6.ql.as_ptr().add(half * 512);
                let qh_base = q6.qh.as_ptr().add(half * 256);

                for sb in 0..4 {
                    let mut acc_lo: [int32x4_t; 8] = [zero_s32; 8];
                    let mut acc_hi: [int32x4_t; 8] = [zero_s32; 8];

                    let q8_base_l = q8.qs.as_ptr().add(half * 512 + sb * 64);
                    let q8_base_h =
                        q8.qs.as_ptr().add(half * 512 + 256 + sb * 64);

                    let mut q8_l: [int8x16_t; 4] = [vdupq_n_s8(0); 4];
                    let mut q8_h: [int8x16_t; 4] = [vdupq_n_s8(0); 4];
                    for k in 0..4 {
                        q8_l[k] = vld1q_s8(q8_base_l.add(k * 16));
                        q8_h[k] = vld1q_s8(q8_base_h.add(k * 16));
                    }

                    let ql_off_base = sb * 128;
                    let qh_off_base = ql_off_base & 255;

                    let mut q6_ql_0123: [uint8x16_t; 4] = [vdupq_n_u8(0); 4];
                    let mut q6_ql_4567: [uint8x16_t; 4] = [vdupq_n_u8(0); 4];
                    let mut q6_qh_0123: [uint8x16_t; 4] = [vdupq_n_u8(0); 4];
                    let mut q6_qh_4567: [uint8x16_t; 4] = [vdupq_n_u8(0); 4];

                    for k in 0..4 {
                        q6_ql_0123[k] =
                            vld1q_u8(ql_base.add(ql_off_base + k * 32));
                        q6_ql_4567[k] =
                            vld1q_u8(ql_base.add(ql_off_base + k * 32 + 16));
                        q6_qh_0123[k] =
                            vld1q_u8(qh_base.add(qh_off_base + k * 32));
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

                    // Apply scales
                    let scale_idx_l = half * 8 + sb;
                    let scale_idx_h = half * 8 + sb + 4;

                    // g=0: columns 0-3
                    let scales_l16_g0: int16x4_t =
                        vld1_s16(q6_scales.as_ptr().add(scale_idx_l * 8));
                    let scales_h16_g0: int16x4_t =
                        vld1_s16(q6_scales.as_ptr().add(scale_idx_h * 8));
                    let scale_vec_l_g0: int32x4_t = vmovl_s16(scales_l16_g0);
                    let scale_vec_h_g0: int32x4_t = vmovl_s16(scales_h16_g0);

                    for row in 0..4 {
                        let idx = row * 2;
                        acc_s32[idx] = vmlaq_s32(
                            acc_s32[idx],
                            acc_lo[row],
                            scale_vec_l_g0,
                        );
                        acc_s32[idx] = vmlaq_s32(
                            acc_s32[idx],
                            acc_hi[row],
                            scale_vec_h_g0,
                        );
                    }

                    // g=1: columns 4-7
                    let scales_l16_g1: int16x4_t =
                        vld1_s16(q6_scales.as_ptr().add(scale_idx_l * 8 + 4));
                    let scales_h16_g1: int16x4_t =
                        vld1_s16(q6_scales.as_ptr().add(scale_idx_h * 8 + 4));
                    let scale_vec_l_g1: int32x4_t = vmovl_s16(scales_l16_g1);
                    let scale_vec_h_g1: int32x4_t = vmovl_s16(scales_h16_g1);

                    for row in 0..4 {
                        let idx = row * 2 + 1;
                        acc_s32[idx] = vmlaq_s32(
                            acc_s32[idx],
                            acc_lo[row + 4],
                            scale_vec_l_g1,
                        );
                        acc_s32[idx] = vmlaq_s32(
                            acc_s32[idx],
                            acc_hi[row + 4],
                            scale_vec_h_g1,
                        );
                    }
                }
            }

            // Apply superblock scales
            for row in 0..4 {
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

        // Store results
        let out = params.output_ptr;
        let of = params.out_features;

        for i in 0..4 {
            let row = row_start + i;
            vst1q_f32(out.add(row * of + col_start), acc_f32[2 * i]);
            vst1q_f32(out.add(row * of + col_start + 4), acc_f32[2 * i + 1]);
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemm_q6_k_8x4_q8_k_x4(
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

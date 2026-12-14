// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

// Quantization: F32 -> Quantized formats

use crate::types::{BlockQ8_0, BlockQ8_K, QK_K, QK8_0};

// ============================================================================
// Q8_K Quantization (for K-quant GEMV input)
// ============================================================================

/// Quantize FP32 vector to Q8_K format
/// Q8_K is used as input format for vec_dot with K-quant weights
/// Quantize row to Q8_K
pub fn quantize_row_q8_k(x: &[f32], y: &mut [BlockQ8_K]) {
    assert!(x.len() % QK_K == 0);
    let nb = x.len() / QK_K;

    for i in 0..nb {
        let x_block = &x[i * QK_K..(i + 1) * QK_K];

        // Find max absolute value and the actual max (could be negative)
        let mut amax = 0.0f32;
        let mut max = 0.0f32;
        for &val in x_block {
            let abs_val = val.abs();
            if abs_val > amax {
                amax = abs_val;
                max = val;
            }
        }

        // Handle zero case
        if amax == 0.0 {
            y[i].d = 0.0;
            y[i].qs.fill(0);
            y[i].bsums.fill(0);
            continue;
        }

        // Calculate inverse scale: -127/max
        // This preserves the sign of max in the scale
        let iscale = -127.0 / max;

        // Quantize values
        for j in 0..QK_K {
            let v = (iscale * x_block[j]).round() as i32;
            y[i].qs[j] = v.min(127).max(-128) as i8;
        }

        // Compute block sums (needed for K-quant dot products)
        for j in 0..16 {
            let mut sum = 0i32;
            for k in 0..16 {
                sum += y[i].qs[j * 16 + k] as i32;
            }
            y[i].bsums[j] = sum as i16;
        }

        // Scale is 1/iscale = -max/127
        y[i].d = 1.0 / iscale;
    }
}

/// Quantize FP32 to Q8_K (NEON optimized version)
/// Quantize row to Q8_K
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn quantize_row_q8_k_neon(x: &[f32], y: &mut [BlockQ8_K]) {
    let n = x.len();
    let nb = (n + QK_K - 1) / QK_K;

    for i in 0..nb {
        let x_ptr = unsafe { x.as_ptr().add(i * QK_K) };

        // Find max absolute value
        let mut max_vals = std::arch::aarch64::vdupq_n_f32(0.0);

        for j in 0..64 {
            let v = unsafe { std::arch::aarch64::vld1q_f32(x_ptr.add(j * 4)) };
            let abs_v = std::arch::aarch64::vabsq_f32(v);
            max_vals = std::arch::aarch64::vmaxq_f32(max_vals, abs_v);
        }

        let amax = std::arch::aarch64::vmaxvq_f32(max_vals);

        if amax == 0.0 {
            y[i].d = 0.0;
            y[i].qs.fill(0);
            y[i].bsums.fill(0);
            continue;
        }

        // Scale: d = amax / 127, iscale = 127 / amax
        // d is always positive
        let iscale = 127.0 / amax;
        y[i].d = amax / 127.0;

        let iscale_vec = std::arch::aarch64::vdupq_n_f32(iscale);

        // Quantize all 256 values - process in groups of 16 for efficient storage
        for j in (0..64).step_by(4) {
            // Load 16 floats
            let v0 = unsafe { std::arch::aarch64::vld1q_f32(x_ptr.add(j * 4)) };
            let v1 = unsafe {
                std::arch::aarch64::vld1q_f32(x_ptr.add((j + 1) * 4))
            };
            let v2 = unsafe {
                std::arch::aarch64::vld1q_f32(x_ptr.add((j + 2) * 4))
            };
            let v3 = unsafe {
                std::arch::aarch64::vld1q_f32(x_ptr.add((j + 3) * 4))
            };

            // Scale, round, convert to int
            let q0 = std::arch::aarch64::vcvtq_s32_f32(
                std::arch::aarch64::vrndnq_f32(std::arch::aarch64::vmulq_f32(
                    v0, iscale_vec,
                )),
            );
            let q1 = std::arch::aarch64::vcvtq_s32_f32(
                std::arch::aarch64::vrndnq_f32(std::arch::aarch64::vmulq_f32(
                    v1, iscale_vec,
                )),
            );
            let q2 = std::arch::aarch64::vcvtq_s32_f32(
                std::arch::aarch64::vrndnq_f32(std::arch::aarch64::vmulq_f32(
                    v2, iscale_vec,
                )),
            );
            let q3 = std::arch::aarch64::vcvtq_s32_f32(
                std::arch::aarch64::vrndnq_f32(std::arch::aarch64::vmulq_f32(
                    v3, iscale_vec,
                )),
            );

            // Clamp to [-128, 127]
            let min_val = std::arch::aarch64::vdupq_n_s32(-128);
            let max_val = std::arch::aarch64::vdupq_n_s32(127);
            let q0_clamped = std::arch::aarch64::vminq_s32(
                std::arch::aarch64::vmaxq_s32(q0, min_val),
                max_val,
            );
            let q1_clamped = std::arch::aarch64::vminq_s32(
                std::arch::aarch64::vmaxq_s32(q1, min_val),
                max_val,
            );
            let q2_clamped = std::arch::aarch64::vminq_s32(
                std::arch::aarch64::vmaxq_s32(q2, min_val),
                max_val,
            );
            let q3_clamped = std::arch::aarch64::vminq_s32(
                std::arch::aarch64::vmaxq_s32(q3, min_val),
                max_val,
            );

            // Pack 4 x int32 -> int16, then int16 -> int8
            // Use narrow operations for efficient packing
            let q01 = std::arch::aarch64::vcombine_s16(
                std::arch::aarch64::vmovn_s32(q0_clamped),
                std::arch::aarch64::vmovn_s32(q1_clamped),
            );
            let q23 = std::arch::aarch64::vcombine_s16(
                std::arch::aarch64::vmovn_s32(q2_clamped),
                std::arch::aarch64::vmovn_s32(q3_clamped),
            );

            // Pack to int8
            let q_16 = std::arch::aarch64::vcombine_s8(
                std::arch::aarch64::vmovn_s16(q01),
                std::arch::aarch64::vmovn_s16(q23),
            );

            // Store 16 int8 values at once
            std::arch::aarch64::vst1q_s8(y[i].qs.as_mut_ptr().add(j * 4), q_16);
        }

        // Compute block sums using NEON
        for j in 0..16 {
            let qs_ptr = unsafe { y[i].qs.as_ptr().add(j * 16) };
            let q8 = unsafe { std::arch::aarch64::vld1q_s8(qs_ptr) };

            // Extend to i16 and add
            let s0 = std::arch::aarch64::vaddq_s16(
                std::arch::aarch64::vmovl_s8(std::arch::aarch64::vget_low_s8(
                    q8,
                )),
                std::arch::aarch64::vmovl_high_s8(q8),
            );

            let sum = std::arch::aarch64::vaddvq_s16(s0);
            y[i].bsums[j] = sum;
        }
    }
}

// ============================================================================
// Q8_0 Quantization (for Q4_0/Q5_0 GEMV input)
// ============================================================================

/// Quantize FP32 vector to Q8_0 format
/// Q8_0 is used as input format for vec_dot with Q4_0/Q5_0 weights
pub fn quantize_row_q8_0(x: &[f32], y: &mut [BlockQ8_0]) {
    assert!(x.len() % QK8_0 == 0);
    let nb = x.len() / QK8_0;

    for i in 0..nb {
        let x_block = &x[i * QK8_0..(i + 1) * QK8_0];

        // Find max absolute value
        let mut amax = 0.0f32;
        for &val in x_block {
            let abs_val = val.abs();
            if abs_val > amax {
                amax = abs_val;
            }
        }

        // Handle zero case
        if amax == 0.0 {
            y[i].d = 0;
            y[i].qs.fill(0);
            continue;
        }

        // Calculate scale (FP16)
        let scale = amax / 127.0;

        // Quantize values
        for j in 0..QK8_0 {
            let v = (x_block[j] / scale).round() as i32;
            y[i].qs[j] = v.min(127).max(-128) as i8;
        }

        y[i].d = crate::types::fp32_to_fp16(scale);
    }
}

/// Quantize FP32 to Q8_0 (NEON optimized version)
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn quantize_row_q8_0_neon(x: &[f32], y: &mut [BlockQ8_0]) {
    let n = x.len();
    let nb = n / QK8_0;

    for i in 0..nb {
        let x_ptr = unsafe { x.as_ptr().add(i * QK8_0) };

        // Find max absolute value across 32 elements
        let mut max_vals = std::arch::aarch64::vdupq_n_f32(0.0);
        for j in 0..8 {
            let v = unsafe { std::arch::aarch64::vld1q_f32(x_ptr.add(j * 4)) };
            max_vals = std::arch::aarch64::vmaxq_f32(
                max_vals,
                std::arch::aarch64::vabsq_f32(v),
            );
        }

        let amax = std::arch::aarch64::vmaxvq_f32(max_vals);

        if amax == 0.0 {
            y[i].d = 0;
            y[i].qs.fill(0);
            continue;
        }

        // Calculate scale
        let scale = amax / 127.0;
        y[i].d = crate::types::fp32_to_fp16(scale);

        let iscale = 127.0 / amax;
        let iscale_vec = std::arch::aarch64::vdupq_n_f32(iscale);

        // Quantize all 32 values - process in groups of 16 for efficient storage
        for j in (0..8).step_by(4) {
            // Load 16 floats
            let v0 = unsafe { std::arch::aarch64::vld1q_f32(x_ptr.add(j * 4)) };
            let v1 = unsafe {
                std::arch::aarch64::vld1q_f32(x_ptr.add((j + 1) * 4))
            };
            let v2 = unsafe {
                std::arch::aarch64::vld1q_f32(x_ptr.add((j + 2) * 4))
            };
            let v3 = unsafe {
                std::arch::aarch64::vld1q_f32(x_ptr.add((j + 3) * 4))
            };

            // Scale, round, convert to int
            let q0 = std::arch::aarch64::vcvtq_s32_f32(
                std::arch::aarch64::vrndnq_f32(std::arch::aarch64::vmulq_f32(
                    v0, iscale_vec,
                )),
            );
            let q1 = std::arch::aarch64::vcvtq_s32_f32(
                std::arch::aarch64::vrndnq_f32(std::arch::aarch64::vmulq_f32(
                    v1, iscale_vec,
                )),
            );
            let q2 = std::arch::aarch64::vcvtq_s32_f32(
                std::arch::aarch64::vrndnq_f32(std::arch::aarch64::vmulq_f32(
                    v2, iscale_vec,
                )),
            );
            let q3 = std::arch::aarch64::vcvtq_s32_f32(
                std::arch::aarch64::vrndnq_f32(std::arch::aarch64::vmulq_f32(
                    v3, iscale_vec,
                )),
            );

            // Clamp to [-128, 127]
            let min_val = std::arch::aarch64::vdupq_n_s32(-128);
            let max_val = std::arch::aarch64::vdupq_n_s32(127);
            let q0_clamped = std::arch::aarch64::vminq_s32(
                std::arch::aarch64::vmaxq_s32(q0, min_val),
                max_val,
            );
            let q1_clamped = std::arch::aarch64::vminq_s32(
                std::arch::aarch64::vmaxq_s32(q1, min_val),
                max_val,
            );
            let q2_clamped = std::arch::aarch64::vminq_s32(
                std::arch::aarch64::vmaxq_s32(q2, min_val),
                max_val,
            );
            let q3_clamped = std::arch::aarch64::vminq_s32(
                std::arch::aarch64::vmaxq_s32(q3, min_val),
                max_val,
            );

            // Pack 4 x int32 -> int16, then int16 -> int8
            let q01 = std::arch::aarch64::vcombine_s16(
                std::arch::aarch64::vmovn_s32(q0_clamped),
                std::arch::aarch64::vmovn_s32(q1_clamped),
            );
            let q23 = std::arch::aarch64::vcombine_s16(
                std::arch::aarch64::vmovn_s32(q2_clamped),
                std::arch::aarch64::vmovn_s32(q3_clamped),
            );

            // Pack to int8
            let q_16 = std::arch::aarch64::vcombine_s8(
                std::arch::aarch64::vmovn_s16(q01),
                std::arch::aarch64::vmovn_s16(q23),
            );

            // Store 16 int8 values at once
            std::arch::aarch64::vst1q_s8(y[i].qs.as_mut_ptr().add(j * 4), q_16);
        }
    }
}

// Public interface
#[cfg(target_arch = "aarch64")]
pub fn quantize_q8_k(x: &[f32], y: &mut [BlockQ8_K]) {
    unsafe { quantize_row_q8_k_neon(x, y) }
}

#[cfg(target_arch = "aarch64")]
pub fn quantize_q8_0(x: &[f32], y: &mut [BlockQ8_0]) {
    unsafe { quantize_row_q8_0_neon(x, y) }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn quantize_q8_k(x: &[f32], y: &mut [BlockQ8_K]) {
    quantize_row_q8_k(x, y)
}

#[cfg(not(target_arch = "aarch64"))]
pub fn quantize_q8_0(x: &[f32], y: &mut [BlockQ8_0]) {
    quantize_row_q8_0(x, y)
}

// ============================================================================
// Fused Quantization: F32 -> Q8_Kx4 (for interleaved GEMM)
// ============================================================================

use crate::types::BlockQ8_Kx4;

/// Fused quantization: 4 rows of F32 -> BlockQ8_Kx4
/// This is the key optimization - quantize and interleave in one pass
///
/// Input layout: 4 rows of `k` elements each, stored row-major
/// Output: interleaved Q8_Kx4 blocks
///
/// Follows reference's ggml_quantize_mat_q8_K_4x4_generic
#[cfg(target_arch = "aarch64")]
pub fn quantize_f32_to_q8_k_x4(
    x: &[f32], // 4 rows * k elements
    y: &mut [BlockQ8_Kx4],
    k: usize, // elements per row (must be multiple of QK_K)
) {
    assert!(k % QK_K == 0, "k must be multiple of QK_K");
    assert!(x.len() >= 4 * k, "input must have 4 rows of k elements");
    let nb = k / QK_K;
    assert!(y.len() >= nb, "output must have at least nb blocks");

    // Process each 256-element block
    for i in 0..nb {
        // Step 1: Find max for each of 4 rows
        let mut amax = [0.0f32; 4];
        let mut max_val = [0.0f32; 4];

        for row in 0..4 {
            for j in 0..QK_K {
                let val = x[row * k + i * QK_K + j];
                let abs_val = val.abs();
                if abs_val > amax[row] {
                    amax[row] = abs_val;
                    max_val[row] = val;
                }
            }
        }

        // Step 2: Compute scales
        // iscale = -127/max (preserves sign)
        // d = 1/iscale = -max/127
        let mut iscale = [0.0f32; 4];
        for row in 0..4 {
            if amax[row] != 0.0 {
                iscale[row] = -127.0 / max_val[row];
                y[i].d[row] = 1.0 / iscale[row];
            } else {
                y[i].d[row] = 0.0;
            }
        }

        // Step 3: Interleave quantized values
        // Interleave pattern (blck_size_interleave = 4):
        // src_offset = (j / 16) * 4 + (j % 4)
        // src_id = (j % 16) / 4
        //
        // This creates: qs[0-3] = elem 0-3 from tokens 0-3
        //              qs[4-7] = elem 4-7 from tokens 0-3
        //              etc.

        // Initialize bsums
        y[i].bsums.fill(0);

        for j in 0..(QK_K * 4) {
            // Compute source indices
            let src_offset = (j / 16) * 4 + (j % 4);
            let src_id = (j % 16) / 4;

            // Get value and quantize
            let val = x[src_id * k + i * QK_K + src_offset];
            let q = (iscale[src_id] * val).round() as i32;
            let q_clamped = q.clamp(-128, 127) as i8;

            y[i].qs[j] = q_clamped;

            // Update bsums
            // bsums index: (((j & 15) >> 2) << 2) + ((j >> 8) << 4) + ((j >> 6) & 3)
            // This maps to: 4 tokens * 16 sub-blocks per token
            let bsum_idx =
                (((j & 15) >> 2) << 2) + ((j >> 8) << 4) + ((j >> 6) & 3);
            y[i].bsums[bsum_idx] += q_clamped as i16;
        }
    }
}

/// NEON-optimized fused quantization
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn quantize_f32_to_q8_k_x4_neon(
    x: &[f32],
    y: &mut [BlockQ8_Kx4],
    k: usize,
) {
    use std::arch::aarch64::*;

    assert!(k % QK_K == 0);
    let nb = k / QK_K;

    // Process each 256-element block
    for i in 0..nb {
        // Initialize bsums
        y[i].bsums.fill(0);

        // Step 1: Find max for each row using NEON
        let mut amax = [0.0f32; 4];
        let mut max_val = [0.0f32; 4];

        for row in 0..4 {
            let row_ptr = x.as_ptr().add(row * k + i * QK_K);
            let mut max_vec = vdupq_n_f32(0.0);

            for j in 0..64 {
                let v = vld1q_f32(row_ptr.add(j * 4));
                let abs_v = vabsq_f32(v);
                max_vec = vmaxq_f32(max_vec, abs_v);
            }

            amax[row] = vmaxvq_f32(max_vec);

            // Find the actual max value (not just abs)
            // Need to check sign
            if amax[row] > 0.0 {
                // Find element with this absolute max
                for j in 0..256 {
                    let val = *row_ptr.add(j);
                    if val.abs() == amax[row] {
                        max_val[row] = val;
                        break;
                    }
                }
            }
        }

        // Step 2: Compute scales
        let mut iscale = [0.0f32; 4];
        for row in 0..4 {
            if amax[row] != 0.0 {
                iscale[row] = -127.0 / max_val[row];
                y[i].d[row] = 1.0 / iscale[row];
            } else {
                y[i].d[row] = 0.0;
            }
        }

        // Step 3: Interleave quantized values using NEON
        // Process in chunks of 16 elements per token
        // Layout: each 16-byte chunk has 4 bytes from each of 4 tokens

        for j_block in 0..64 {
            // j_block corresponds to output bytes [j_block*16, (j_block+1)*16)
            // For each output position, we need:
            // - src_offset = base + 0..3
            // - src_id = 0..3

            // Determine which 16-element group within QK_K
            let qk_group = j_block / 4; // 0..15
            let interleave_group = j_block % 4; // 0..3

            // Base element index within QK_K for this group
            let base_elem = qk_group * 16 + interleave_group * 4;

            // Load 4 elements from each of 4 tokens
            let mut q_vals: [i8; 16] = [0; 16];

            for tok in 0..4 {
                let row_ptr = x.as_ptr().add(tok * k + i * QK_K + base_elem);
                let iscale_vec = vdupq_n_f32(iscale[tok]);

                // Load 4 floats
                let v = vld1q_f32(row_ptr);

                // Scale and round (use vrndaq for round-ties-away-from-zero like scalar version)
                let scaled = vmulq_f32(v, iscale_vec);
                let rounded = vrndaq_f32(scaled);
                let q_int = vcvtq_s32_f32(rounded);

                // Clamp to [-128, 127]
                let clamped = vminq_s32(
                    vmaxq_s32(q_int, vdupq_n_s32(-128)),
                    vdupq_n_s32(127),
                );

                // Pack to i8
                let q16 = vmovn_s32(clamped);

                // Store at correct positions in q_vals
                // Interleave pattern: bytes [0-3] = elem 0 of tokens 0-3
                //                     bytes [4-7] = elem 1 of tokens 0-3
                // So token tok's elem e goes to byte [tok*4 + e]
                // Note: vget_lane requires constant lane index
                q_vals[tok * 4 + 0] = vget_lane_s16(q16, 0) as i8;
                q_vals[tok * 4 + 1] = vget_lane_s16(q16, 1) as i8;
                q_vals[tok * 4 + 2] = vget_lane_s16(q16, 2) as i8;
                q_vals[tok * 4 + 3] = vget_lane_s16(q16, 3) as i8;
            }

            // Store the 16 interleaved bytes
            let out_offset = j_block * 16;
            std::ptr::copy_nonoverlapping(
                q_vals.as_ptr(),
                y[i].qs.as_mut_ptr().add(out_offset),
                16,
            );

            // Update bsums for this block using the same formula as scalar version
            // bsum_idx = (((j & 15) >> 2) << 2) + ((j >> 8) << 4) + ((j >> 6) & 3)
            // For j_local=0..15:
            // - j_local=0..3: bsum_idx = 0 + offset
            // - j_local=4..7: bsum_idx = 4 + offset
            // - j_local=8..11: bsum_idx = 8 + offset
            // - j_local=12..15: bsum_idx = 12 + offset
            // where offset = (j >> 8) << 4 + (j >> 6) & 3 = 0 for j < 64
            //
            // q_vals layout: [tok0_elem0-3, tok1_elem0-3, tok2_elem0-3, tok3_elem0-3]
            // And interleave pattern:
            // - j_local=0..3 (j=0..3): tok=0's elem 0-3 -> q_vals[0..4]
            // - j_local=4..7 (j=4..7): tok=1's elem 0-3 -> q_vals[4..8]
            // etc.
            //
            // So for j_local, the correct mapping is:
            // bsum_idx = (j_local / 4) * 4 + (j_block / 16) * 16 + (j_block / 4 % 4)
            // Simplified: bsum_idx = (j_local / 4) * 4 + extra terms from j >> 8 and j >> 6
            let extra = ((j_block * 16) >> 8) << 4; // (j >> 8) << 4
            let extra2 = ((j_block * 16) >> 6) & 3; // (j >> 6) & 3
            for j_local in 0..16 {
                let j = j_block * 16 + j_local;
                let bsum_idx = (((j & 15) >> 2) << 2) + extra + extra2;
                // For this j_local, which q_vals element?
                // j_local=0..3 -> token0's elem 0-3 -> q_vals[0..4]
                // j_local=4..7 -> token1's elem 0-3 -> q_vals[4..8]
                // So j_local maps to q_vals[j_local]
                y[i].bsums[bsum_idx] += q_vals[j_local] as i16;
            }
        }
    }
}

/// Public interface for fused quantization (NEON version)
#[cfg(target_arch = "aarch64")]
pub fn quantize_f32_to_q8_k_x4_neon_wrapper(
    x: &[f32],
    y: &mut [BlockQ8_Kx4],
    k: usize,
) {
    unsafe { quantize_f32_to_q8_k_x4_neon(x, y, k) }
}

/// Fallback scalar version for non-aarch64
#[cfg(not(target_arch = "aarch64"))]
pub fn quantize_f32_to_q8_k_x4(x: &[f32], y: &mut [BlockQ8_Kx4], k: usize) {
    unimplemented!("Fused quantization requires aarch64 with NEON");
}

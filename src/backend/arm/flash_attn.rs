// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

// Flash Attention using online softmax algorithm (NEON optimized)
// Allow uppercase variable names for mathematical notation (M, S, KQ, VKQ)
#![allow(non_snake_case)]
// Allow unsafe in unsafe functions for NEON intrinsics
#![allow(unused_unsafe)]
//
// Supported KV cache formats:
// - F32: flash_attn_f32 (debug reference)
// - F16: flash_attn_f16 (fused F32·F16 vec_dot via NEON fcvtl)
// - Q8_0: flash_attn_q8_0 / flash_attn_q8_0_optimized
//
// TODO: K-quants flash attention for general-purpose engine completeness:
// - Q4_0, Q4_1: 4-bit quantization with scale (optional)
// - Q5_0, Q5_1: 5-bit quantization (optional)
// - Q4_K, Q5_K, Q6_K: K-quant superblocks (optional)
// These formats are rarely used for KV cache in practice (llama.cpp defaults to F16),
// but may be needed for maximum memory efficiency on constrained devices.

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

/// Load 4 fp16 values and convert to float32x4_t using NEON fcvtl instruction
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn vld1q_f16_to_f32(ptr: *const half::f16) -> float32x4_t {
    // Load 4 fp16 values (8 bytes) as uint8x8_t, then convert to float32x4_t
    let data = vld1_u8(ptr as *const u8);
    let f16_vec = vreinterpret_u16_u8(data);
    // Use inline asm for fcvtl which converts 4xf16 to 4xf32
    let result: float32x4_t;
    std::arch::asm!(
        "fcvtl {result:v}.4s, {f16:v}.4h",
        f16 = in(vreg) f16_vec,
        result = out(vreg) result,
        options(nomem, preserves_flags)
    );
    result
}

/// Fast NEON exp approximation (adapted from reference/ARM)
/// Maximum error ~1.5 ULPs, numbers above 88.38 flush to inf, below -103.97 flush to zero
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_expf(x: float32x4_t) -> float32x4_t {
    let r = vdupq_n_f32(12582912.0); // 0x1.8p23f
    let z = vfmaq_f32(r, x, vdupq_n_f32(1.442695f32)); // log2(e)
    let n = vsubq_f32(z, r);
    let b = vfmsq_f32(
        vfmsq_f32(x, n, vdupq_n_f32(0.693147f32)), // log(2)
        n,
        vdupq_n_f32(2.416_839e-7f32),
    );
    let e = vshlq_n_u32(vreinterpretq_u32_f32(z), 23);
    let k = vreinterpretq_f32_u32(vaddq_u32(
        e,
        vreinterpretq_u32_f32(vdupq_n_f32(1.0)),
    ));
    let c = vcagtq_f32(n, vdupq_n_f32(126.0));
    let u = vmulq_f32(b, b);

    // Polynomial approximation
    let c0 = vdupq_n_f32(0.999892f32);
    let c1 = vdupq_n_f32(0.499567f32);
    let c2 = vdupq_n_f32(0.166614f32);
    let c3 = vdupq_n_f32(0.042003f32);
    let c4 = vdupq_n_f32(0.008266f32);

    let poly1 = vfmaq_f32(c3, c4, b);
    let poly2 = vfmaq_f32(c2, poly1, b);
    let poly3 = vfmaq_f32(c1, poly2, b);
    let poly4 = vmulq_f32(c0, b);
    let j = vfmaq_f32(poly4, poly3, u);

    // Fast path: no overflow/underflow
    let c_mask = vreinterpretq_u64_u32(c);
    if vaddvq_u64(c_mask) == 0 {
        return vfmaq_f32(k, j, k);
    }

    // Handle overflow/underflow
    let d = vandq_u32(vclezq_f32(n), vdupq_n_u32(2164260864));
    let s1 = vreinterpretq_f32_u32(vaddq_u32(d, vdupq_n_u32(2130706432)));
    let s2 = vreinterpretq_f32_u32(vsubq_u32(e, d));
    vbslq_f32(
        vcagtq_f32(n, vdupq_n_f32(192.0)),
        vmulq_f32(s1, s1),
        vbslq_f32(c, vmulq_f32(vfmaq_f32(s2, s2, j), s1), vfmaq_f32(k, k, j)),
    )
}

/// Fast scalar exp using NEON (extracts single element)
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn fast_expf(x: f32) -> f32 {
    let vec = vdupq_n_f32(x);
    let result = neon_expf(vec);
    vgetq_lane_f32(result, 0)
}

/// FP32 Flash Attention (NEON optimized)
/// Online softmax: compute Q·K and accumulate V in single pass
/// No heap allocation - optimized for decode (n_tokens=1)
#[cfg(target_arch = "aarch64")]
pub fn flash_attn_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    mask: Option<&[f32]>,
    output: &mut [f32],
    head_dim: usize,
    n_kv: usize,
    scale: f32,
) {
    assert_eq!(q.len(), head_dim);
    assert_eq!(k.len(), n_kv * head_dim);
    assert_eq!(v.len(), n_kv * head_dim);
    assert_eq!(output.len(), head_dim);
    assert!(head_dim % 4 == 0, "head_dim must be multiple of 4 for NEON");

    unsafe {
        // Initialize output to zero
        let np = head_dim & !15;
        let mut i = 0;
        while i < np {
            vst1q_f32(output.as_mut_ptr().add(i), vdupq_n_f32(0.0));
            vst1q_f32(output.as_mut_ptr().add(i + 4), vdupq_n_f32(0.0));
            vst1q_f32(output.as_mut_ptr().add(i + 8), vdupq_n_f32(0.0));
            vst1q_f32(output.as_mut_ptr().add(i + 12), vdupq_n_f32(0.0));
            i += 16;
        }
        for j in np..head_dim {
            output[j] = 0.0;
        }

        let mut m = f32::NEG_INFINITY;
        let mut s = 0.0f32;

        for i_kv in 0..n_kv {
            // Q·K dot product using NEON
            let k_row = k.as_ptr().add(i_kv * head_dim);
            let v_row = v.as_ptr().add(i_kv * head_dim);

            // Prefetch next K and V rows to L1 cache (8 positions ahead)
            // This significantly improves performance for long sequences
            if i_kv + 8 < n_kv {
                use std::arch::asm;
                asm!(
                    "prfm pldl1keep, [{0}]",
                    "prfm pldl1keep, [{1}]",
                    in(reg) k.as_ptr().add((i_kv + 8) * head_dim),
                    in(reg) v.as_ptr().add((i_kv + 8) * head_dim),
                    options(nomem, preserves_flags)
                );
            }

            let mut kq = 0.0f32;

            // NEON dot product
            let mut sum0 = vdupq_n_f32(0.0);
            let mut sum1 = vdupq_n_f32(0.0);
            let mut sum2 = vdupq_n_f32(0.0);
            let mut sum3 = vdupq_n_f32(0.0);

            let mut d = 0;
            while d < np {
                let qv0 = vld1q_f32(q.as_ptr().add(d));
                let kv0 = vld1q_f32(k_row.add(d));
                let qv1 = vld1q_f32(q.as_ptr().add(d + 4));
                let kv1 = vld1q_f32(k_row.add(d + 4));
                let qv2 = vld1q_f32(q.as_ptr().add(d + 8));
                let kv2 = vld1q_f32(k_row.add(d + 8));
                let qv3 = vld1q_f32(q.as_ptr().add(d + 12));
                let kv3 = vld1q_f32(k_row.add(d + 12));

                sum0 = vmlaq_f32(sum0, qv0, kv0);
                sum1 = vmlaq_f32(sum1, qv1, kv1);
                sum2 = vmlaq_f32(sum2, qv2, kv2);
                sum3 = vmlaq_f32(sum3, qv3, kv3);
                d += 16;
            }

            sum0 = vaddq_f32(sum0, sum1);
            sum2 = vaddq_f32(sum2, sum3);
            sum0 = vaddq_f32(sum0, sum2);
            kq = vaddvq_f32(sum0);

            // Handle remainder
            for j in np..head_dim {
                kq += q[j] * *k_row.add(j);
            }

            // Apply scale
            kq *= scale;

            // Apply mask
            if let Some(mask) = mask {
                kq += mask[i_kv];
                if mask[i_kv] == f32::NEG_INFINITY {
                    continue;
                }
            }

            let m_old = m;
            let m_scale: f32;
            let k_vs: f32;

            // Use NEON exp for better performance
            // Handle special case: exp(-inf) = 0
            let diff = if kq > m {
                m = kq;
                m_old - m
            } else {
                kq - m
            };

            if diff == f32::NEG_INFINITY {
                // exp(-inf) = 0
                if kq > m_old {
                    m_scale = 0.0;
                    k_vs = 1.0;
                } else {
                    m_scale = 1.0;
                    k_vs = 0.0;
                }
            } else {
                let diff_vec = vdupq_n_f32(diff);
                let exp_result = neon_expf(diff_vec);
                // vdupq_n_f32 creates a vector with 4 identical values
                // neon_expf returns a vector with 4 identical exp values
                // We only need the first element (not sum of all 4)
                let exp_val = vgetq_lane_f32(exp_result, 0);

                if kq > m_old {
                    m_scale = exp_val;
                    k_vs = 1.0;
                } else {
                    m_scale = 1.0;
                    k_vs = exp_val;
                }
            }

            // Scale output using NEON
            let m_scale_vec = vdupq_n_f32(m_scale);
            d = 0;
            while d < np {
                let out0 = vld1q_f32(output.as_ptr().add(d));
                vst1q_f32(
                    output.as_mut_ptr().add(d),
                    vmulq_f32(out0, m_scale_vec),
                );
                let out1 = vld1q_f32(output.as_ptr().add(d + 4));
                vst1q_f32(
                    output.as_mut_ptr().add(d + 4),
                    vmulq_f32(out1, m_scale_vec),
                );
                let out2 = vld1q_f32(output.as_ptr().add(d + 8));
                vst1q_f32(
                    output.as_mut_ptr().add(d + 8),
                    vmulq_f32(out2, m_scale_vec),
                );
                let out3 = vld1q_f32(output.as_ptr().add(d + 12));
                vst1q_f32(
                    output.as_mut_ptr().add(d + 12),
                    vmulq_f32(out3, m_scale_vec),
                );
                d += 16;
            }
            for j in np..head_dim {
                output[j] *= m_scale;
            }

            // Accumulate V * k_vs using NEON
            let k_vs_vec = vdupq_n_f32(k_vs);
            d = 0;
            while d < np {
                let out0 = vld1q_f32(output.as_ptr().add(d));
                let vv0 = vld1q_f32(v_row.add(d));
                vst1q_f32(
                    output.as_mut_ptr().add(d),
                    vmlaq_f32(out0, vv0, k_vs_vec),
                );
                let out1 = vld1q_f32(output.as_ptr().add(d + 4));
                let vv1 = vld1q_f32(v_row.add(d + 4));
                vst1q_f32(
                    output.as_mut_ptr().add(d + 4),
                    vmlaq_f32(out1, vv1, k_vs_vec),
                );
                let out2 = vld1q_f32(output.as_ptr().add(d + 8));
                let vv2 = vld1q_f32(v_row.add(d + 8));
                vst1q_f32(
                    output.as_mut_ptr().add(d + 8),
                    vmlaq_f32(out2, vv2, k_vs_vec),
                );
                let out3 = vld1q_f32(output.as_ptr().add(d + 12));
                let vv3 = vld1q_f32(v_row.add(d + 12));
                vst1q_f32(
                    output.as_mut_ptr().add(d + 12),
                    vmlaq_f32(out3, vv3, k_vs_vec),
                );
                d += 16;
            }
            for j in np..head_dim {
                output[j] += *v_row.add(j) * k_vs;
            }

            s = s * m_scale + k_vs;
        }

        // Final normalization
        if s > 0.0 {
            let inv_s = 1.0 / s;
            let inv_s_vec = vdupq_n_f32(inv_s);
            let mut d = 0;
            while d < np {
                let out0 = vld1q_f32(output.as_ptr().add(d));
                vst1q_f32(
                    output.as_mut_ptr().add(d),
                    vmulq_f32(out0, inv_s_vec),
                );
                let out1 = vld1q_f32(output.as_ptr().add(d + 4));
                vst1q_f32(
                    output.as_mut_ptr().add(d + 4),
                    vmulq_f32(out1, inv_s_vec),
                );
                let out2 = vld1q_f32(output.as_ptr().add(d + 8));
                vst1q_f32(
                    output.as_mut_ptr().add(d + 8),
                    vmulq_f32(out2, inv_s_vec),
                );
                let out3 = vld1q_f32(output.as_ptr().add(d + 12));
                vst1q_f32(
                    output.as_mut_ptr().add(d + 12),
                    vmulq_f32(out3, inv_s_vec),
                );
                d += 16;
            }
            for j in np..head_dim {
                output[j] *= inv_s;
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn flash_attn_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    mask: Option<&[f32]>,
    output: &mut [f32],
    head_dim: usize,
    n_kv: usize,
    scale: f32,
) {
    assert_eq!(q.len(), head_dim);
    assert_eq!(k.len(), n_kv * head_dim);
    assert_eq!(v.len(), n_kv * head_dim);
    assert_eq!(output.len(), head_dim);

    for i in 0..head_dim {
        output[i] = 0.0;
    }

    let mut m = f32::NEG_INFINITY;
    let mut s = 0.0f32;

    for i_kv in 0..n_kv {
        let mut kq = 0.0f32;
        for d in 0..head_dim {
            kq += q[d] * k[i_kv * head_dim + d];
        }
        kq *= scale;

        if let Some(mask) = mask {
            kq += mask[i_kv];
            if mask[i_kv] == f32::NEG_INFINITY {
                continue;
            }
        }

        let m_old = m;
        let m_scale: f32;
        let k_vs: f32;

        if kq > m {
            m = kq;
            m_scale = fast_expf(m_old - m);
            k_vs = 1.0;
        } else {
            m_scale = 1.0;
            k_vs = fast_expf(kq - m);
        }

        for d in 0..head_dim {
            output[d] *= m_scale;
        }

        for d in 0..head_dim {
            output[d] += v[i_kv * head_dim + d] * k_vs;
        }

        s = s * m_scale + k_vs;
    }

    if s > 0.0 {
        let inv_s = 1.0 / s;
        for d in 0..head_dim {
            output[d] *= inv_s;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_flash_attn_basic() {
        let head_dim = 4;
        let n_kv = 3;

        let q = vec![1.0f32, 0.0, 0.0, 0.0];

        let k =
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];

        let v =
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0];

        let mut output = vec![0.0f32; head_dim];

        flash_attn_f32(&q, &k, &v, None, &mut output, head_dim, n_kv, 1.0);

        assert!(output.iter().all(|&v| v > 0.0));
        assert!((output[0] - 3.54).abs() < 0.1);
    }
}

use crate::types::{BlockQ8_0, QK8_0, fp16_to_fp32};

/// Flash Attention with F16 KV cache
/// K and V are stored as F16, Q is FP32
/// Uses fused F32·F16 dot product for K, converts V to F32 for accumulation
#[cfg(target_arch = "aarch64")]
pub fn flash_attn_f16(
    q: &[f32],
    k_cache: &[half::f16],
    v_cache: &[half::f16],
    mask: Option<&[f32]>,
    output: &mut [f32],
    head_dim: usize,
    n_kv: usize,
    scale: f32,
) {
    assert_eq!(q.len(), head_dim);
    assert_eq!(k_cache.len(), n_kv * head_dim);
    assert_eq!(v_cache.len(), n_kv * head_dim);
    assert_eq!(output.len(), head_dim);
    assert!(head_dim % 4 == 0, "head_dim must be multiple of 4 for NEON");

    unsafe {
        // Initialize output to zero
        let np = head_dim & !15;
        let mut i = 0;
        while i < np {
            vst1q_f32(output.as_mut_ptr().add(i), vdupq_n_f32(0.0));
            vst1q_f32(output.as_mut_ptr().add(i + 4), vdupq_n_f32(0.0));
            vst1q_f32(output.as_mut_ptr().add(i + 8), vdupq_n_f32(0.0));
            vst1q_f32(output.as_mut_ptr().add(i + 12), vdupq_n_f32(0.0));
            i += 16;
        }
        for j in np..head_dim {
            output[j] = 0.0;
        }

        let mut m = f32::NEG_INFINITY;
        let mut s = 0.0f32;

        for i_kv in 0..n_kv {
            let k_row = k_cache.as_ptr().add(i_kv * head_dim);
            let v_row = v_cache.as_ptr().add(i_kv * head_dim);

            // Prefetch next K and V rows
            if i_kv + 8 < n_kv {
                use std::arch::asm;
                asm!(
                    "prfm pldl1keep, [{0}]",
                    "prfm pldl1keep, [{1}]",
                    in(reg) k_cache.as_ptr().add((i_kv + 8) * head_dim),
                    in(reg) v_cache.as_ptr().add((i_kv + 8) * head_dim),
                    options(nomem, preserves_flags)
                );
            }

            // Fused F32·F16 dot product using fcvtl to convert F16 to F32 in registers
            let mut sum0 = vdupq_n_f32(0.0);
            let mut sum1 = vdupq_n_f32(0.0);
            let mut sum2 = vdupq_n_f32(0.0);
            let mut sum3 = vdupq_n_f32(0.0);

            let mut d = 0;
            while d < np {
                // Load 4 F32 values of Q
                let qv0 = vld1q_f32(q.as_ptr().add(d));
                let qv1 = vld1q_f32(q.as_ptr().add(d + 4));
                let qv2 = vld1q_f32(q.as_ptr().add(d + 8));
                let qv3 = vld1q_f32(q.as_ptr().add(d + 12));

                // Load 4 F16 values and convert to F32 using fcvtl
                let kv_f16_0 = vld1q_f16_to_f32(k_row.add(d));
                let kv_f16_1 = vld1q_f16_to_f32(k_row.add(d + 4));
                let kv_f16_2 = vld1q_f16_to_f32(k_row.add(d + 8));
                let kv_f16_3 = vld1q_f16_to_f32(k_row.add(d + 12));

                sum0 = vmlaq_f32(sum0, qv0, kv_f16_0);
                sum1 = vmlaq_f32(sum1, qv1, kv_f16_1);
                sum2 = vmlaq_f32(sum2, qv2, kv_f16_2);
                sum3 = vmlaq_f32(sum3, qv3, kv_f16_3);
                d += 16;
            }

            sum0 = vaddq_f32(sum0, sum1);
            sum2 = vaddq_f32(sum2, sum3);
            sum0 = vaddq_f32(sum0, sum2);
            let mut kq = vaddvq_f32(sum0);

            // Handle remainder
            for j in np..head_dim {
                kq += q[j] * (*k_row.add(j)).to_f32();
            }

            kq *= scale;

            // Apply mask
            if let Some(mask) = mask {
                kq += mask[i_kv];
                if mask[i_kv] == f32::NEG_INFINITY {
                    continue;
                }
            }

            let m_old = m;
            let m_scale: f32;
            let k_vs: f32;

            let diff = if kq > m {
                m = kq;
                m_old - m
            } else {
                kq - m
            };

            if diff == f32::NEG_INFINITY {
                if kq > m_old {
                    m_scale = 0.0;
                    k_vs = 1.0;
                } else {
                    m_scale = 1.0;
                    k_vs = 0.0;
                }
            } else {
                let diff_vec = vdupq_n_f32(diff);
                let exp_result = neon_expf(diff_vec);
                let exp_val = vgetq_lane_f32(exp_result, 0);

                if kq > m_old {
                    m_scale = exp_val;
                    k_vs = 1.0;
                } else {
                    m_scale = 1.0;
                    k_vs = exp_val;
                }
            }

            // Scale output
            let m_scale_vec = vdupq_n_f32(m_scale);
            d = 0;
            while d < np {
                let out0 = vld1q_f32(output.as_ptr().add(d));
                vst1q_f32(
                    output.as_mut_ptr().add(d),
                    vmulq_f32(out0, m_scale_vec),
                );
                let out1 = vld1q_f32(output.as_ptr().add(d + 4));
                vst1q_f32(
                    output.as_mut_ptr().add(d + 4),
                    vmulq_f32(out1, m_scale_vec),
                );
                let out2 = vld1q_f32(output.as_ptr().add(d + 8));
                vst1q_f32(
                    output.as_mut_ptr().add(d + 8),
                    vmulq_f32(out2, m_scale_vec),
                );
                let out3 = vld1q_f32(output.as_ptr().add(d + 12));
                vst1q_f32(
                    output.as_mut_ptr().add(d + 12),
                    vmulq_f32(out3, m_scale_vec),
                );
                d += 16;
            }
            for j in np..head_dim {
                output[j] *= m_scale;
            }

            // Accumulate V * k_vs (convert F16 to F32 on the fly)
            let k_vs_vec = vdupq_n_f32(k_vs);
            d = 0;
            while d < np {
                // Load and convert F16 V to F32
                let vv_f16_0 = vld1q_f16_to_f32(v_row.add(d));
                let vv_f16_1 = vld1q_f16_to_f32(v_row.add(d + 4));
                let vv_f16_2 = vld1q_f16_to_f32(v_row.add(d + 8));
                let vv_f16_3 = vld1q_f16_to_f32(v_row.add(d + 12));

                let out0 = vld1q_f32(output.as_ptr().add(d));
                vst1q_f32(
                    output.as_mut_ptr().add(d),
                    vmlaq_f32(out0, vv_f16_0, k_vs_vec),
                );
                let out1 = vld1q_f32(output.as_ptr().add(d + 4));
                vst1q_f32(
                    output.as_mut_ptr().add(d + 4),
                    vmlaq_f32(out1, vv_f16_1, k_vs_vec),
                );
                let out2 = vld1q_f32(output.as_ptr().add(d + 8));
                vst1q_f32(
                    output.as_mut_ptr().add(d + 8),
                    vmlaq_f32(out2, vv_f16_2, k_vs_vec),
                );
                let out3 = vld1q_f32(output.as_ptr().add(d + 12));
                vst1q_f32(
                    output.as_mut_ptr().add(d + 12),
                    vmlaq_f32(out3, vv_f16_3, k_vs_vec),
                );
                d += 16;
            }
            for j in np..head_dim {
                output[j] += (*v_row.add(j)).to_f32() * k_vs;
            }

            s = s * m_scale + k_vs;
        }

        // Normalize output
        if s > 0.0 {
            let inv_s = 1.0 / s;
            let inv_s_vec = vdupq_n_f32(inv_s);
            let mut d = 0;
            while d < np {
                let out0 = vld1q_f32(output.as_ptr().add(d));
                vst1q_f32(
                    output.as_mut_ptr().add(d),
                    vmulq_f32(out0, inv_s_vec),
                );
                let out1 = vld1q_f32(output.as_ptr().add(d + 4));
                vst1q_f32(
                    output.as_mut_ptr().add(d + 4),
                    vmulq_f32(out1, inv_s_vec),
                );
                let out2 = vld1q_f32(output.as_ptr().add(d + 8));
                vst1q_f32(
                    output.as_mut_ptr().add(d + 8),
                    vmulq_f32(out2, inv_s_vec),
                );
                let out3 = vld1q_f32(output.as_ptr().add(d + 12));
                vst1q_f32(
                    output.as_mut_ptr().add(d + 12),
                    vmulq_f32(out3, inv_s_vec),
                );
                d += 16;
            }
            for j in np..head_dim {
                output[j] *= inv_s;
            }
        }
    }
}

/// Fallback F16 flash attention for non-NEON platforms
#[cfg(not(target_arch = "aarch64"))]
pub fn flash_attn_f16(
    q: &[f32],
    k_cache: &[half::f16],
    v_cache: &[half::f16],
    mask: Option<&[f32]>,
    output: &mut [f32],
    head_dim: usize,
    n_kv: usize,
    scale: f32,
) {
    assert_eq!(q.len(), head_dim);
    assert_eq!(k_cache.len(), n_kv * head_dim);
    assert_eq!(v_cache.len(), n_kv * head_dim);
    assert_eq!(output.len(), head_dim);

    for i in 0..head_dim {
        output[i] = 0.0;
    }

    let mut m = f32::NEG_INFINITY;
    let mut s = 0.0f32;

    for i_kv in 0..n_kv {
        let mut kq = 0.0f32;
        for d in 0..head_dim {
            kq += q[d] * k_cache[i_kv * head_dim + d].to_f32();
        }
        kq *= scale;

        if let Some(mask) = mask {
            kq += mask[i_kv];
            if mask[i_kv] == f32::NEG_INFINITY {
                continue;
            }
        }

        let m_old = m;
        let m_scale: f32;
        let k_vs: f32;

        if kq > m {
            m = kq;
            m_scale = (m_old - m).exp();
            k_vs = 1.0;
        } else {
            m_scale = 1.0;
            k_vs = (kq - m).exp();
        }

        for d in 0..head_dim {
            output[d] = output[d] * m_scale
                + v_cache[i_kv * head_dim + d].to_f32() * k_vs;
        }

        s = s * m_scale + k_vs;
    }

    if s > 0.0 {
        for d in 0..head_dim {
            output[d] /= s;
        }
    }
}

/// Flash Attention with Q8_0 quantized KV cache
/// K and V are stored in Q8_0 format, Q is FP32
#[cfg(target_arch = "aarch64")]
pub fn flash_attn_q8_0(
    q: &[f32],
    k_cache: &[BlockQ8_0],
    v_cache: &[BlockQ8_0],
    n_kv: usize,
    head_dim: usize,
    output: &mut [f32],
    scale: f32,
) {
    assert_eq!(q.len(), head_dim);
    assert_eq!(output.len(), head_dim);

    let nb_per_row = (head_dim + QK8_0 - 1) / QK8_0;
    assert!(k_cache.len() >= n_kv * nb_per_row);
    assert!(v_cache.len() >= n_kv * nb_per_row);

    unsafe {
        let np = head_dim & !15;

        // Initialize output
        for i in 0..head_dim {
            output[i] = 0.0;
        }

        let mut m = f32::NEG_INFINITY;
        let mut s = 0.0f32;

        for i_kv in 0..n_kv {
            // Get K and V rows
            let k_row = k_cache.as_ptr().add(i_kv * nb_per_row);
            let v_row = v_cache.as_ptr().add(i_kv * nb_per_row);

            // Prefetch next K and V rows (8 positions ahead)
            if i_kv + 8 < n_kv {
                use std::arch::asm;
                asm!(
                    "prfm pldl1keep, [{0}]",
                    "prfm pldl1keep, [{1}]",
                    in(reg) k_cache.as_ptr().add((i_kv + 8) * nb_per_row),
                    in(reg) v_cache.as_ptr().add((i_kv + 8) * nb_per_row),
                    options(nomem, preserves_flags)
                );
            }

            // Compute Q·K score using FP32 x Q8_0 dot product
            let mut kq = 0.0f32;

            for ib in 0..nb_per_row {
                let k_block = &*k_row.add(ib);
                let k_scale = crate::types::fp16_to_fp32(k_block.d);
                let k_offset = ib * QK8_0;
                let k_len = (QK8_0).min(head_dim - k_offset);

                // FP32 x Q8_0 dot product
                let mut sum0 = vdupq_n_f32(0.0);
                let mut sum1 = vdupq_n_f32(0.0);

                let mut d = 0;
                while d + 7 < k_len {
                    let qv = vld1q_f32(q.as_ptr().add(k_offset + d));
                    let kv = vcvtq_f32_s32(vmovl_s16(vld1_s16(
                        k_block.qs.as_ptr().add(d) as *const i16,
                    )));
                    sum0 = vmlaq_f32(sum0, qv, vmulq_n_f32(kv, k_scale));

                    let qv2 = vld1q_f32(q.as_ptr().add(k_offset + d + 4));
                    let kv2 = vcvtq_f32_s32(vmovl_s16(vld1_s16(
                        k_block.qs.as_ptr().add(d + 4) as *const i16,
                    )));
                    sum1 = vmlaq_f32(sum1, qv2, vmulq_n_f32(kv2, k_scale));

                    d += 8;
                }

                sum0 = vaddq_f32(sum0, sum1);
                kq += vaddvq_f32(sum0);

                // Handle remainder
                for j in d..k_len {
                    kq += q[k_offset + j] * (k_block.qs[j] as f32 * k_scale);
                }
            }

            kq *= scale;

            // Online softmax
            let m_old = m;
            let m_scale: f32;
            let k_vs: f32;

            // Use NEON exp for better performance
            let diff = if kq > m {
                m = kq;
                m_old - m
            } else {
                kq - m
            };

            if diff == f32::NEG_INFINITY {
                if kq > m_old {
                    m_scale = 0.0;
                    k_vs = 1.0;
                } else {
                    m_scale = 1.0;
                    k_vs = 0.0;
                }
            } else {
                let diff_vec = vdupq_n_f32(diff);
                let exp_result = neon_expf(diff_vec);
                let exp_val = vgetq_lane_f32(exp_result, 0);

                if kq > m_old {
                    m_scale = exp_val;
                    k_vs = 1.0;
                } else {
                    m_scale = 1.0;
                    k_vs = exp_val;
                }
            }

            // Scale output
            let m_scale_vec = vdupq_n_f32(m_scale);
            let mut d = 0;
            while d < np {
                let out = vld1q_f32(output.as_ptr().add(d));
                vst1q_f32(
                    output.as_mut_ptr().add(d),
                    vmulq_f32(out, m_scale_vec),
                );
                d += 4;
            }
            for j in np..head_dim {
                output[j] *= m_scale;
            }

            // Dequantize V and accumulate
            for ib in 0..nb_per_row {
                let v_block = &*v_row.add(ib);
                let v_scale = crate::types::fp16_to_fp32(v_block.d) * k_vs;
                let v_offset = ib * QK8_0;
                let v_len = (QK8_0).min(head_dim - v_offset);

                let v_scale_vec = vdupq_n_f32(v_scale);
                let mut d = 0;
                while d + 7 < v_len {
                    let out = vld1q_f32(output.as_ptr().add(v_offset + d));
                    let vv = vcvtq_f32_s32(vmovl_s16(vld1_s16(
                        v_block.qs.as_ptr().add(d) as *const i16,
                    )));
                    vst1q_f32(
                        output.as_mut_ptr().add(v_offset + d),
                        vmlaq_f32(out, vv, v_scale_vec),
                    );

                    let out2 = vld1q_f32(output.as_ptr().add(v_offset + d + 4));
                    let vv2 = vcvtq_f32_s32(vmovl_s16(vld1_s16(
                        v_block.qs.as_ptr().add(d + 4) as *const i16,
                    )));
                    vst1q_f32(
                        output.as_mut_ptr().add(v_offset + d + 4),
                        vmlaq_f32(out2, vv2, v_scale_vec),
                    );

                    d += 8;
                }
                for j in d..v_len {
                    output[v_offset + j] += v_block.qs[j] as f32 * v_scale;
                }
            }

            s = s * m_scale + k_vs;
        }

        // Final normalization
        if s > 0.0 {
            let inv_s = 1.0 / s;
            let inv_s_vec = vdupq_n_f32(inv_s);
            let mut d = 0;
            while d < np {
                let out = vld1q_f32(output.as_ptr().add(d));
                vst1q_f32(
                    output.as_mut_ptr().add(d),
                    vmulq_f32(out, inv_s_vec),
                );
                d += 4;
            }
            for j in np..head_dim {
                output[j] *= inv_s;
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn flash_attn_q8_0(
    q: &[f32],
    k_cache: &[BlockQ8_0],
    v_cache: &[BlockQ8_0],
    n_kv: usize,
    head_dim: usize,
    output: &mut [f32],
    scale: f32,
) {
    let nb_per_row = (head_dim + QK8_0 - 1) / QK8_0;

    // Initialize output
    for i in 0..head_dim {
        output[i] = 0.0;
    }

    let mut m = f32::NEG_INFINITY;
    let mut s = 0.0f32;

    for i_kv in 0..n_kv {
        // Compute Q·K score
        let mut kq = 0.0f32;
        for ib in 0..nb_per_row {
            let k_block = &k_cache[i_kv * nb_per_row + ib];
            let k_scale = crate::types::fp16_to_fp32(k_block.d);
            let k_offset = ib * QK8_0;
            let k_len = (QK8_0).min(head_dim - k_offset);

            for j in 0..k_len {
                kq += q[k_offset + j] * (k_block.qs[j] as f32 * k_scale);
            }
        }
        kq *= scale;

        // Online softmax
        let m_old = m;
        let m_scale: f32;
        let k_vs: f32;

        if kq > m {
            m = kq;
            m_scale = fast_expf(m_old - m);
            k_vs = 1.0;
        } else {
            m_scale = 1.0;
            k_vs = fast_expf(kq - m);
        }

        // Scale output
        for j in 0..head_dim {
            output[j] *= m_scale;
        }

        // Dequantize V and accumulate
        for ib in 0..nb_per_row {
            let v_block = &v_cache[i_kv * nb_per_row + ib];
            let v_scale = crate::types::fp16_to_fp32(v_block.d) * k_vs;
            let v_offset = ib * QK8_0;
            let v_len = (QK8_0).min(head_dim - v_offset);

            for j in 0..v_len {
                output[v_offset + j] += v_block.qs[j] as f32 * v_scale;
            }
        }

        s = s * m_scale + k_vs;
    }

    // Final normalization
    if s > 0.0 {
        let inv_s = 1.0 / s;
        for j in 0..head_dim {
            output[j] *= inv_s;
        }
    }
}

/// Fused vec_mad: y += weight * V (Q8_0 format)
/// Optimized: uses NEON for i8->f32 conversion and FMA
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn vec_mad_f32_q8_0(
    y: &mut [f32],
    v: &[BlockQ8_0],
    weight: f32,
    n: usize,
) {
    let nb = n / QK8_0;

    for b in 0..nb {
        let block = &v[b];
        let scale = fp16_to_fp32(block.d);
        let combined_scale = scale * weight;

        let y_ptr = y.as_mut_ptr().add(b * QK8_0);
        let w_vec = vdupq_n_f32(combined_scale);

        for i in (0..QK8_0).step_by(8) {
            // Load 8 i8 values
            let k_i8 = vld1_s8(block.qs.as_ptr().add(i));
            // Widen to 8 i16
            let k_i16 = vmovl_s8(k_i8);
            // Split and widen to 8 i32
            let k_i32_0 = vmovl_s16(vget_low_s16(k_i16));
            let k_i32_1 = vmovl_s16(vget_high_s16(k_i16));
            // Convert to f32
            let k_f32_0 = vcvtq_f32_s32(k_i32_0);
            let k_f32_1 = vcvtq_f32_s32(k_i32_1);

            // Load y and do FMA: y += weight * scale * k
            let y_0 = vld1q_f32(y_ptr.add(i));
            let y_1 = vld1q_f32(y_ptr.add(i + 4));

            // Use FMA for better precision and performance
            vst1q_f32(y_ptr.add(i), vfmaq_f32(y_0, k_f32_0, w_vec));
            vst1q_f32(y_ptr.add(i + 4), vfmaq_f32(y_1, k_f32_1, w_vec));
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn vec_mad_f32_q8_0(y: &mut [f32], v: &[BlockQ8_0], weight: f32, n: usize) {
    let nb = n / QK8_0;

    for b in 0..nb {
        let block = &v[b];
        let scale = fp16_to_fp32(block.d);
        let combined_scale = scale * weight;

        for j in 0..QK8_0 {
            y[b * QK8_0 + j] += block.qs[j] as f32 * combined_scale;
        }
    }
}

/// Flash Attention with Q8_0 quantized KV cache (optimized version)
/// Key optimizations:
/// 1. Quantize Q to Q8_0 once per head (not per KV position)
/// 2. Use Q8_0 × Q8_0 vec_dot for scores
/// 3. Use vec_mad_f32_q8_0 for V accumulation
/// 4. Use thread-local buffers to avoid allocation
#[cfg(target_arch = "aarch64")]
pub fn flash_attn_q8_0_optimized(
    q: &[f32],
    k_cache: &[BlockQ8_0],
    v_cache: &[BlockQ8_0],
    n_kv: usize,
    head_dim: usize,
    output: &mut [f32],
    scale: f32,
) {
    assert_eq!(q.len(), head_dim);
    assert_eq!(output.len(), head_dim);

    let nb_per_row = (head_dim + QK8_0 - 1) / QK8_0;
    assert!(k_cache.len() >= n_kv * nb_per_row);
    assert!(v_cache.len() >= n_kv * nb_per_row);

    // Thread-local buffers to avoid per-call allocation
    use std::cell::RefCell;
    thread_local! {
        static Q_Q8: RefCell<Vec<BlockQ8_0>> = RefCell::new(Vec::new());
        static SCORES: RefCell<Vec<f32>> = RefCell::new(Vec::new());
    }

    // Get thread-local buffers
    Q_Q8.with(|q_q8_cell| {
        SCORES.with(|scores_cell| {
            let mut q_q8_guard = q_q8_cell.borrow_mut();
            let mut scores_guard = scores_cell.borrow_mut();

            // Resize buffers if needed
            if q_q8_guard.len() < nb_per_row {
                q_q8_guard
                    .resize(nb_per_row, BlockQ8_0 { d: 0, qs: [0i8; 32] });
            }
            if scores_guard.len() < n_kv {
                scores_guard.resize(n_kv, 0.0);
            }

            let q_q8 = &mut q_q8_guard[..nb_per_row];
            let scores = &mut scores_guard[..n_kv];

            unsafe {
                // Step 1: Quantize Q to Q8_0 once (key optimization!)
                crate::backend::arm::quant::quantize_q8_0(q, q_q8);

                // Step 2: Compute all Q·K scores using batch function
                crate::backend::arm::vec_dot::vec_dot_q8_0_batch_k(
                    q_q8, k_cache, scores, nb_per_row, n_kv, scale,
                );

                // Step 3: Online softmax with V accumulation using vec_mad
                let mut m = f32::NEG_INFINITY;
                let mut s = 0.0f32;

                // Initialize output to zero
                for i in 0..head_dim {
                    output[i] = 0.0;
                }

                for i_kv in 0..n_kv {
                    let kq = scores[i_kv];

                    // Online softmax update
                    let m_old = m;
                    let m_scale: f32;
                    let k_vs: f32;

                    if kq > m {
                        m = kq;
                        m_scale = fast_expf(m_old - m);
                        k_vs = 1.0;
                    } else {
                        m_scale = 1.0;
                        k_vs = fast_expf(kq - m);
                    }

                    // Scale existing output
                    for j in 0..head_dim {
                        output[j] *= m_scale;
                    }

                    // Accumulate V using vec_mad (optimized!)
                    let v_row =
                        &v_cache[i_kv * nb_per_row..(i_kv + 1) * nb_per_row];
                    vec_mad_f32_q8_0(output, v_row, k_vs, head_dim);

                    s = s * m_scale + k_vs;
                }

                // Final normalization
                if s > 0.0 {
                    let inv_s = 1.0 / s;
                    for j in 0..head_dim {
                        output[j] *= inv_s;
                    }
                }
            }
        });
    });
}

#[cfg(not(target_arch = "aarch64"))]
pub fn flash_attn_q8_0_optimized(
    q: &[f32],
    k_cache: &[BlockQ8_0],
    v_cache: &[BlockQ8_0],
    n_kv: usize,
    head_dim: usize,
    output: &mut [f32],
    scale: f32,
) {
    // Use scalar version
    flash_attn_q8_0(q, k_cache, v_cache, n_kv, head_dim, output, scale);
}

// ============================================================================
// Tiled Flash Attention for batch prefill
// ============================================================================

/// Tile sizes for flash attention
const Q_TILE_SZ: usize = 32; // Number of Q vectors per tile
const KV_TILE_SZ: usize = 64; // Number of KV rows per tile (reference uses 64)

/// SIMD-optimized small GEMM for attention
/// Computes C[M x N] += A[M x K] * B[K x N]
/// Based on reference's simd_gemm with 4x4 microkernel
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn simd_gemm(
    c: &mut [f32], // [M, N]
    a: &[f32],     // [M, K]
    b: &[f32],     // [K, N]
    m: usize,
    k: usize,
    n: usize,
) {
    use std::arch::aarch64::*;

    const EPR: usize = 4; // NEON processes 4 floats at a time
    const RM: usize = 4; // Process 4 rows at a time (like reference)
    const RN: usize = 4; // Process 4 vector-widths at a time (16 floats)

    // Main loop: 4x16 microkernel
    let mut ii = 0;
    while ii + RM <= m {
        let mut jj = 0;
        // Process 16 columns at a time
        while jj + RN * EPR <= n {
            // 4x16 microkernel: 4 rows × 4 vector registers
            let mut acc: [[float32x4_t; RN]; RM] = [[vdupq_n_f32(0.0); RN]; RM];

            // Load accumulators from C
            for i in 0..RM {
                for r in 0..RN {
                    acc[i][r] =
                        vld1q_f32(c.as_ptr().add((ii + i) * n + jj + r * EPR));
                }
            }

            // K-loop: multiply-accumulate
            for kk in 0..k {
                // Load B row: RN vectors
                let b_vals: [float32x4_t; RN] = [
                    vld1q_f32(b.as_ptr().add(kk * n + jj)),
                    vld1q_f32(b.as_ptr().add(kk * n + jj + EPR)),
                    vld1q_f32(b.as_ptr().add(kk * n + jj + 2 * EPR)),
                    vld1q_f32(b.as_ptr().add(kk * n + jj + 3 * EPR)),
                ];

                // For each row, broadcast A value and do FMA with all B vectors
                for i in 0..RM {
                    let a_val = vdupq_n_f32(a[(ii + i) * k + kk]);
                    for r in 0..RN {
                        acc[i][r] = vfmaq_f32(acc[i][r], b_vals[r], a_val);
                    }
                }
            }

            // Store accumulators to C
            for i in 0..RM {
                for r in 0..RN {
                    vst1q_f32(
                        c.as_mut_ptr().add((ii + i) * n + jj + r * EPR),
                        acc[i][r],
                    );
                }
            }
            jj += RN * EPR;
        }

        // Tail columns: process 4 at a time
        while jj + EPR <= n {
            let mut acc: [float32x4_t; RM] = [vdupq_n_f32(0.0); RM];

            for i in 0..RM {
                acc[i] = vld1q_f32(c.as_ptr().add((ii + i) * n + jj));
            }

            for kk in 0..k {
                let b_val = vld1q_f32(b.as_ptr().add(kk * n + jj));
                for i in 0..RM {
                    acc[i] = vfmaq_f32(
                        acc[i],
                        b_val,
                        vdupq_n_f32(a[(ii + i) * k + kk]),
                    );
                }
            }

            for i in 0..RM {
                vst1q_f32(c.as_mut_ptr().add((ii + i) * n + jj), acc[i]);
            }
            jj += EPR;
        }

        // Final tail columns: scalar
        while jj < n {
            for i in 0..RM {
                let mut sum = c[(ii + i) * n + jj];
                for kk in 0..k {
                    sum += a[(ii + i) * k + kk] * b[kk * n + jj];
                }
                c[(ii + i) * n + jj] = sum;
            }
            jj += 1;
        }

        ii += RM;
    }

    // Tail rows: process 1 row at a time
    while ii < m {
        let mut jj = 0;
        while jj + EPR <= n {
            let mut acc = vld1q_f32(c.as_ptr().add(ii * n + jj));
            for kk in 0..k {
                acc = vfmaq_f32(
                    acc,
                    vld1q_f32(b.as_ptr().add(kk * n + jj)),
                    vdupq_n_f32(a[ii * k + kk]),
                );
            }
            vst1q_f32(c.as_mut_ptr().add(ii * n + jj), acc);
            jj += EPR;
        }
        while jj < n {
            let mut sum = c[ii * n + jj];
            for kk in 0..k {
                sum += a[ii * k + kk] * b[kk * n + jj];
            }
            c[ii * n + jj] = sum;
            jj += 1;
        }
        ii += 1;
    }
}

/// Tiled Flash Attention for multiple Q vectors (batch prefill)
/// Processes Q_TILE_SZ Q vectors at once for better cache utilization
#[cfg(target_arch = "aarch64")]
pub fn flash_attn_tiled(
    q_batch: &[f32],    // [n_q, head_dim]
    k_cache: &[f32],    // [n_kv, head_dim]
    v_cache: &[f32],    // [n_kv, head_dim]
    output: &mut [f32], // [n_q, head_dim]
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    scale: f32,
) {
    assert_eq!(q_batch.len(), n_q * head_dim);
    assert_eq!(k_cache.len(), n_kv * head_dim);
    assert_eq!(v_cache.len(), n_kv * head_dim);
    assert_eq!(output.len(), n_q * head_dim);
    assert!(head_dim % 4 == 0, "head_dim must be multiple of 4 for NEON");

    unsafe {
        let np = head_dim & !15;

        // Process Q in tiles
        for iq_start in (0..n_q).step_by(Q_TILE_SZ) {
            let iq_end = (iq_start + Q_TILE_SZ).min(n_q);
            let tile_q = iq_end - iq_start;

            // Per-Q accumulators: M[i] = max score, S[i] = sum of exp
            let mut M: [f32; Q_TILE_SZ] = [f32::NEG_INFINITY; Q_TILE_SZ];
            let mut S: [f32; Q_TILE_SZ] = [0.0; Q_TILE_SZ];

            // VKQ accumulator for each Q in tile
            // Stack-allocated for small head_dim, heap for larger
            let mut VKQ: Vec<[f32; 128]> = vec![[0.0; 128]; Q_TILE_SZ];
            let vkq_slice = if head_dim <= 128 {
                &mut VKQ[..tile_q]
            } else {
                // For larger head_dim, use separate allocation
                let mut large_vkq = vec![vec![0.0f32; head_dim]; tile_q];
                // Process KV in tiles
                for ikv_start in (0..n_kv).step_by(KV_TILE_SZ) {
                    let ikv_end = (ikv_start + KV_TILE_SZ).min(n_kv);
                    let tile_kv = ikv_end - ikv_start;

                    // Compute Q·K scores for this tile
                    // KQ[q][k] = Q[q] · K[k] * scale
                    let mut KQ: Vec<[f32; KV_TILE_SZ]> =
                        vec![[0.0; KV_TILE_SZ]; Q_TILE_SZ];

                    for iq in 0..tile_q {
                        let q_ptr =
                            q_batch.as_ptr().add((iq_start + iq) * head_dim);
                        for ikv in 0..tile_kv {
                            let k_ptr = k_cache
                                .as_ptr()
                                .add((ikv_start + ikv) * head_dim);

                            // NEON dot product
                            let mut sum0 = vdupq_n_f32(0.0);
                            let mut sum1 = vdupq_n_f32(0.0);
                            let mut sum2 = vdupq_n_f32(0.0);
                            let mut sum3 = vdupq_n_f32(0.0);

                            let mut d = 0;
                            while d < np {
                                let qv0 = vld1q_f32(q_ptr.add(d));
                                let kv0 = vld1q_f32(k_ptr.add(d));
                                let qv1 = vld1q_f32(q_ptr.add(d + 4));
                                let kv1 = vld1q_f32(k_ptr.add(d + 4));
                                let qv2 = vld1q_f32(q_ptr.add(d + 8));
                                let kv2 = vld1q_f32(k_ptr.add(d + 8));
                                let qv3 = vld1q_f32(q_ptr.add(d + 12));
                                let kv3 = vld1q_f32(k_ptr.add(d + 12));

                                sum0 = vmlaq_f32(sum0, qv0, kv0);
                                sum1 = vmlaq_f32(sum1, qv1, kv1);
                                sum2 = vmlaq_f32(sum2, qv2, kv2);
                                sum3 = vmlaq_f32(sum3, qv3, kv3);
                                d += 16;
                            }

                            sum0 = vaddq_f32(sum0, sum1);
                            sum2 = vaddq_f32(sum2, sum3);
                            sum0 = vaddq_f32(sum0, sum2);
                            let mut kq = vaddvq_f32(sum0);

                            // Handle remainder
                            for j in np..head_dim {
                                kq += *q_ptr.add(j) * *k_ptr.add(j);
                            }

                            KQ[iq][ikv] = kq * scale;
                        }
                    }

                    // Online softmax update for this KV tile
                    for iq in 0..tile_q {
                        for ikv in 0..tile_kv {
                            let kq = KQ[iq][ikv];
                            let m_old = M[iq];

                            let m_scale: f32;
                            let k_vs: f32;

                            if kq > M[iq] {
                                M[iq] = kq;
                                m_scale = fast_expf(m_old - M[iq]);
                                k_vs = 1.0;
                            } else {
                                m_scale = 1.0;
                                k_vs = fast_expf(kq - M[iq]);
                            }

                            // Scale existing accumulator
                            let out_ptr = large_vkq[iq].as_mut_ptr();
                            let v_ptr = v_cache
                                .as_ptr()
                                .add((ikv_start + ikv) * head_dim);
                            let m_scale_vec = vdupq_n_f32(m_scale);
                            let k_vs_vec = vdupq_n_f32(k_vs);

                            let mut d = 0;
                            while d < np {
                                let out0 = vld1q_f32(out_ptr.add(d));
                                let vv0 = vld1q_f32(v_ptr.add(d));
                                let scaled = vmulq_f32(out0, m_scale_vec);
                                vst1q_f32(
                                    out_ptr.add(d),
                                    vmlaq_f32(scaled, vv0, k_vs_vec),
                                );

                                let out1 = vld1q_f32(out_ptr.add(d + 4));
                                let vv1 = vld1q_f32(v_ptr.add(d + 4));
                                let scaled1 = vmulq_f32(out1, m_scale_vec);
                                vst1q_f32(
                                    out_ptr.add(d + 4),
                                    vmlaq_f32(scaled1, vv1, k_vs_vec),
                                );

                                let out2 = vld1q_f32(out_ptr.add(d + 8));
                                let vv2 = vld1q_f32(v_ptr.add(d + 8));
                                let scaled2 = vmulq_f32(out2, m_scale_vec);
                                vst1q_f32(
                                    out_ptr.add(d + 8),
                                    vmlaq_f32(scaled2, vv2, k_vs_vec),
                                );

                                let out3 = vld1q_f32(out_ptr.add(d + 12));
                                let vv3 = vld1q_f32(v_ptr.add(d + 12));
                                let scaled3 = vmulq_f32(out3, m_scale_vec);
                                vst1q_f32(
                                    out_ptr.add(d + 12),
                                    vmlaq_f32(scaled3, vv3, k_vs_vec),
                                );

                                d += 16;
                            }
                            for j in np..head_dim {
                                large_vkq[iq][j] = large_vkq[iq][j] * m_scale
                                    + *v_ptr.add(j) * k_vs;
                            }

                            S[iq] = S[iq] * m_scale + k_vs;
                        }
                    }
                }

                // Final normalization and write output
                for iq in 0..tile_q {
                    if S[iq] > 0.0 {
                        let inv_s = 1.0 / S[iq];
                        let out_ptr =
                            output.as_mut_ptr().add((iq_start + iq) * head_dim);
                        let inv_s_vec = vdupq_n_f32(inv_s);

                        let mut d = 0;
                        while d < np {
                            let out0 = vld1q_f32(large_vkq[iq].as_ptr().add(d));
                            vst1q_f32(
                                out_ptr.add(d),
                                vmulq_f32(out0, inv_s_vec),
                            );
                            let out1 =
                                vld1q_f32(large_vkq[iq].as_ptr().add(d + 4));
                            vst1q_f32(
                                out_ptr.add(d + 4),
                                vmulq_f32(out1, inv_s_vec),
                            );
                            let out2 =
                                vld1q_f32(large_vkq[iq].as_ptr().add(d + 8));
                            vst1q_f32(
                                out_ptr.add(d + 8),
                                vmulq_f32(out2, inv_s_vec),
                            );
                            let out3 =
                                vld1q_f32(large_vkq[iq].as_ptr().add(d + 12));
                            vst1q_f32(
                                out_ptr.add(d + 12),
                                vmulq_f32(out3, inv_s_vec),
                            );
                            d += 16;
                        }
                        for j in np..head_dim {
                            *out_ptr.add(j) = large_vkq[iq][j] * inv_s;
                        }
                    }
                }
                return;
            };

            // Process KV in tiles (for head_dim <= 128)
            for ikv_start in (0..n_kv).step_by(KV_TILE_SZ) {
                let ikv_end = (ikv_start + KV_TILE_SZ).min(n_kv);
                let tile_kv = ikv_end - ikv_start;

                // Compute Q·K scores for this tile
                // KQ[q][k] = Q[q] · K[k] * scale
                let mut KQ: Vec<[f32; KV_TILE_SZ]> =
                    vec![[0.0; KV_TILE_SZ]; Q_TILE_SZ];

                for iq in 0..tile_q {
                    let q_ptr =
                        q_batch.as_ptr().add((iq_start + iq) * head_dim);
                    for ikv in 0..tile_kv {
                        let k_ptr =
                            k_cache.as_ptr().add((ikv_start + ikv) * head_dim);

                        // NEON dot product
                        let mut sum0 = vdupq_n_f32(0.0);
                        let mut sum1 = vdupq_n_f32(0.0);
                        let mut sum2 = vdupq_n_f32(0.0);
                        let mut sum3 = vdupq_n_f32(0.0);

                        let mut d = 0;
                        while d < np {
                            let qv0 = vld1q_f32(q_ptr.add(d));
                            let kv0 = vld1q_f32(k_ptr.add(d));
                            let qv1 = vld1q_f32(q_ptr.add(d + 4));
                            let kv1 = vld1q_f32(k_ptr.add(d + 4));
                            let qv2 = vld1q_f32(q_ptr.add(d + 8));
                            let kv2 = vld1q_f32(k_ptr.add(d + 8));
                            let qv3 = vld1q_f32(q_ptr.add(d + 12));
                            let kv3 = vld1q_f32(k_ptr.add(d + 12));

                            sum0 = vmlaq_f32(sum0, qv0, kv0);
                            sum1 = vmlaq_f32(sum1, qv1, kv1);
                            sum2 = vmlaq_f32(sum2, qv2, kv2);
                            sum3 = vmlaq_f32(sum3, qv3, kv3);
                            d += 16;
                        }

                        sum0 = vaddq_f32(sum0, sum1);
                        sum2 = vaddq_f32(sum2, sum3);
                        sum0 = vaddq_f32(sum0, sum2);
                        let mut kq = vaddvq_f32(sum0);

                        // Handle remainder
                        for j in np..head_dim {
                            kq += *q_ptr.add(j) * *k_ptr.add(j);
                        }

                        KQ[iq][ikv] = kq * scale;
                    }
                }

                // Online softmax update for this KV tile
                for iq in 0..tile_q {
                    for ikv in 0..tile_kv {
                        let kq = KQ[iq][ikv];
                        let m_old = M[iq];

                        let m_scale: f32;
                        let k_vs: f32;

                        if kq > M[iq] {
                            M[iq] = kq;
                            m_scale = fast_expf(m_old - M[iq]);
                            k_vs = 1.0;
                        } else {
                            m_scale = 1.0;
                            k_vs = fast_expf(kq - M[iq]);
                        }

                        // Scale existing accumulator
                        let v_ptr =
                            v_cache.as_ptr().add((ikv_start + ikv) * head_dim);
                        let m_scale_vec = vdupq_n_f32(m_scale);
                        let k_vs_vec = vdupq_n_f32(k_vs);

                        let mut d = 0;
                        while d < np {
                            let out0 = vld1q_f32(vkq_slice[iq].as_ptr().add(d));
                            let vv0 = vld1q_f32(v_ptr.add(d));
                            let scaled = vmulq_f32(out0, m_scale_vec);
                            vkq_slice[iq][d] =
                                vaddvq_f32(vmlaq_f32(scaled, vv0, k_vs_vec));

                            let out1 =
                                vld1q_f32(vkq_slice[iq].as_ptr().add(d + 4));
                            let vv1 = vld1q_f32(v_ptr.add(d + 4));
                            let scaled1 = vmulq_f32(out1, m_scale_vec);
                            vkq_slice[iq][d + 4] =
                                vaddvq_f32(vmlaq_f32(scaled1, vv1, k_vs_vec));

                            d += 8;
                        }
                        for j in np..head_dim {
                            vkq_slice[iq][j] = vkq_slice[iq][j] * m_scale
                                + *v_ptr.add(j) * k_vs;
                        }

                        S[iq] = S[iq] * m_scale + k_vs;
                    }
                }
            }

            // Final normalization and write output
            for iq in 0..tile_q {
                if S[iq] > 0.0 {
                    let inv_s = 1.0 / S[iq];
                    let out_ptr =
                        output.as_mut_ptr().add((iq_start + iq) * head_dim);
                    let inv_s_vec = vdupq_n_f32(inv_s);

                    let mut d = 0;
                    while d < np {
                        let out0 = vld1q_f32(vkq_slice[iq].as_ptr().add(d));
                        vst1q_f32(out_ptr.add(d), vmulq_f32(out0, inv_s_vec));
                        let out1 = vld1q_f32(vkq_slice[iq].as_ptr().add(d + 4));
                        vst1q_f32(
                            out_ptr.add(d + 4),
                            vmulq_f32(out1, inv_s_vec),
                        );
                        d += 8;
                    }
                    for j in np..head_dim {
                        *out_ptr.add(j) = vkq_slice[iq][j] * inv_s;
                    }
                }
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn flash_attn_tiled(
    q_batch: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    output: &mut [f32],
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    scale: f32,
) {
    // Fallback: process each Q separately
    for iq in 0..n_q {
        let q = &q_batch[iq * head_dim..(iq + 1) * head_dim];
        let out = &mut output[iq * head_dim..(iq + 1) * head_dim];
        flash_attn_f32(q, k_cache, v_cache, None, out, head_dim, n_kv, scale);
    }
}

/// Multi-head tiled flash attention
/// Processes all heads for a batch of Q vectors
pub fn flash_attn_multihead_tiled(
    q_batch: &[f32],    // [n_q, n_heads, head_dim]
    k_cache: &[f32],    // [n_kv_heads, max_seq, head_dim]
    v_cache: &[f32],    // [n_kv_heads, max_seq, head_dim]
    output: &mut [f32], // [n_q, n_heads, head_dim]
    n_q: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_len: usize, // Current KV length (may be less than max_seq)
    scale: f32,
) {
    // For each head, compute attention
    // This can be parallelized across heads
    for h in 0..n_heads {
        let kv_head_idx = h * n_kv_heads / n_heads;

        // Get K/V cache for this head
        let k_head = &k_cache[kv_head_idx * kv_len * head_dim
            ..(kv_head_idx + 1) * kv_len * head_dim];
        let v_head = &v_cache[kv_head_idx * kv_len * head_dim
            ..(kv_head_idx + 1) * kv_len * head_dim];

        // Get Q batch for this head
        let q_head: Vec<f32> = (0..n_q)
            .flat_map(|iq| {
                let offset = iq * n_heads * head_dim + h * head_dim;
                q_batch[offset..offset + head_dim].to_vec()
            })
            .collect();

        // Get output for this head
        let mut out_head: Vec<f32> = vec![0.0; n_q * head_dim];

        flash_attn_tiled(
            &q_head,
            k_head,
            v_head,
            &mut out_head,
            n_q,
            kv_len,
            head_dim,
            scale,
        );

        // Write back to output
        for iq in 0..n_q {
            let src_offset = iq * head_dim;
            let dst_offset = iq * n_heads * head_dim + h * head_dim;
            output[dst_offset..dst_offset + head_dim]
                .copy_from_slice(&out_head[src_offset..src_offset + head_dim]);
        }
    }
}

/// Tiled Flash Attention with causal mask for prefill
/// Q[i] can only attend to K[0..i+1], V[0..i+1]
/// This is the key optimization for batch prefill
#[cfg(target_arch = "aarch64")]
pub fn flash_attn_causal_tiled(
    q_batch: &[f32],    // [n_q, head_dim]
    k_cache: &[f32],    // [n_kv, head_dim] where n_kv >= n_q
    v_cache: &[f32],    // [n_kv, head_dim]
    output: &mut [f32], // [n_q, head_dim]
    n_q: usize,
    kv_offset: usize, // Starting position in KV cache (for continuing prefill)
    head_dim: usize,
    scale: f32,
) {
    assert_eq!(q_batch.len(), n_q * head_dim);
    assert_eq!(output.len(), n_q * head_dim);
    // Each Q[i] attends to K[kv_offset..kv_offset+i+1], V[kv_offset..kv_offset+i+1]

    unsafe {
        let np = head_dim & !15;

        // Process Q in tiles
        for iq_start in (0..n_q).step_by(Q_TILE_SZ) {
            let iq_end = (iq_start + Q_TILE_SZ).min(n_q);
            let tile_q = iq_end - iq_start;

            // Per-Q accumulators
            let mut M: [f32; Q_TILE_SZ] = [f32::NEG_INFINITY; Q_TILE_SZ];
            let mut S: [f32; Q_TILE_SZ] = [0.0; Q_TILE_SZ];

            // VKQ accumulator
            let mut VKQ: Vec<Vec<f32>> = vec![vec![0.0; head_dim]; tile_q];

            // For causal attention, each Q[i] sees different KV length
            // Q[0] sees 1 KV, Q[1] sees 2 KV, etc.
            // We process KV in tiles, but each Q has different valid range

            // Maximum KV length for this tile
            let max_kv_for_tile = kv_offset + iq_end;

            // Process KV in tiles
            for ikv_start in (kv_offset..max_kv_for_tile).step_by(KV_TILE_SZ) {
                let ikv_end = (ikv_start + KV_TILE_SZ).min(max_kv_for_tile);
                let tile_kv = ikv_end - ikv_start;

                // For each Q in the tile, determine if this KV tile is valid
                for iq in 0..tile_q {
                    let q_idx = iq_start + iq;
                    let q_kv_end = kv_offset + q_idx + 1; // Q[i] sees K[0..i+1]

                    // Skip if this KV tile is beyond Q's valid range
                    if ikv_start >= q_kv_end {
                        continue;
                    }

                    // Determine valid KV range for this Q
                    let valid_kv_start = ikv_start;
                    let valid_kv_end = ikv_end.min(q_kv_end);

                    let q_ptr = q_batch.as_ptr().add(q_idx * head_dim);

                    // Compute Q·K scores for valid KV positions
                    for ikv in valid_kv_start..valid_kv_end {
                        let local_ikv = ikv - ikv_start;
                        let k_ptr = k_cache.as_ptr().add(ikv * head_dim);

                        // NEON dot product
                        let mut sum0 = vdupq_n_f32(0.0);
                        let mut sum1 = vdupq_n_f32(0.0);
                        let mut sum2 = vdupq_n_f32(0.0);
                        let mut sum3 = vdupq_n_f32(0.0);

                        let mut d = 0;
                        while d < np {
                            let qv0 = vld1q_f32(q_ptr.add(d));
                            let kv0 = vld1q_f32(k_ptr.add(d));
                            let qv1 = vld1q_f32(q_ptr.add(d + 4));
                            let kv1 = vld1q_f32(k_ptr.add(d + 4));
                            let qv2 = vld1q_f32(q_ptr.add(d + 8));
                            let kv2 = vld1q_f32(k_ptr.add(d + 8));
                            let qv3 = vld1q_f32(q_ptr.add(d + 12));
                            let kv3 = vld1q_f32(k_ptr.add(d + 12));

                            sum0 = vmlaq_f32(sum0, qv0, kv0);
                            sum1 = vmlaq_f32(sum1, qv1, kv1);
                            sum2 = vmlaq_f32(sum2, qv2, kv2);
                            sum3 = vmlaq_f32(sum3, qv3, kv3);
                            d += 16;
                        }

                        sum0 = vaddq_f32(sum0, sum1);
                        sum2 = vaddq_f32(sum2, sum3);
                        sum0 = vaddq_f32(sum0, sum2);
                        let mut kq = vaddvq_f32(sum0);

                        // Handle remainder
                        for j in np..head_dim {
                            kq += *q_ptr.add(j) * *k_ptr.add(j);
                        }

                        let kq = kq * scale;

                        // Online softmax update
                        let m_old = M[iq];
                        let m_scale: f32;
                        let k_vs: f32;

                        if kq > M[iq] {
                            M[iq] = kq;
                            m_scale = fast_expf(m_old - M[iq]);
                            k_vs = 1.0;
                        } else {
                            m_scale = 1.0;
                            k_vs = fast_expf(kq - M[iq]);
                        }

                        // Scale existing accumulator and add V
                        let v_ptr = v_cache.as_ptr().add(ikv * head_dim);
                        let m_scale_vec = vdupq_n_f32(m_scale);
                        let k_vs_vec = vdupq_n_f32(k_vs);

                        let out_ptr = VKQ[iq].as_mut_ptr();

                        let mut d = 0;
                        while d < np {
                            let out0 = vld1q_f32(out_ptr.add(d));
                            let vv0 = vld1q_f32(v_ptr.add(d));
                            let scaled = vmulq_f32(out0, m_scale_vec);
                            vst1q_f32(
                                out_ptr.add(d),
                                vmlaq_f32(scaled, vv0, k_vs_vec),
                            );

                            let out1 = vld1q_f32(out_ptr.add(d + 4));
                            let vv1 = vld1q_f32(v_ptr.add(d + 4));
                            let scaled1 = vmulq_f32(out1, m_scale_vec);
                            vst1q_f32(
                                out_ptr.add(d + 4),
                                vmlaq_f32(scaled1, vv1, k_vs_vec),
                            );

                            let out2 = vld1q_f32(out_ptr.add(d + 8));
                            let vv2 = vld1q_f32(v_ptr.add(d + 8));
                            let scaled2 = vmulq_f32(out2, m_scale_vec);
                            vst1q_f32(
                                out_ptr.add(d + 8),
                                vmlaq_f32(scaled2, vv2, k_vs_vec),
                            );

                            let out3 = vld1q_f32(out_ptr.add(d + 12));
                            let vv3 = vld1q_f32(v_ptr.add(d + 12));
                            let scaled3 = vmulq_f32(out3, m_scale_vec);
                            vst1q_f32(
                                out_ptr.add(d + 12),
                                vmlaq_f32(scaled3, vv3, k_vs_vec),
                            );

                            d += 16;
                        }
                        for j in np..head_dim {
                            VKQ[iq][j] =
                                VKQ[iq][j] * m_scale + *v_ptr.add(j) * k_vs;
                        }

                        S[iq] = S[iq] * m_scale + k_vs;
                    }
                }
            }

            // Final normalization and write output
            for iq in 0..tile_q {
                if S[iq] > 0.0 {
                    let inv_s = 1.0 / S[iq];
                    let out_ptr =
                        output.as_mut_ptr().add((iq_start + iq) * head_dim);
                    let inv_s_vec = vdupq_n_f32(inv_s);

                    let mut d = 0;
                    while d < np {
                        let out0 = vld1q_f32(VKQ[iq].as_ptr().add(d));
                        vst1q_f32(out_ptr.add(d), vmulq_f32(out0, inv_s_vec));
                        let out1 = vld1q_f32(VKQ[iq].as_ptr().add(d + 4));
                        vst1q_f32(
                            out_ptr.add(d + 4),
                            vmulq_f32(out1, inv_s_vec),
                        );
                        let out2 = vld1q_f32(VKQ[iq].as_ptr().add(d + 8));
                        vst1q_f32(
                            out_ptr.add(d + 8),
                            vmulq_f32(out2, inv_s_vec),
                        );
                        let out3 = vld1q_f32(VKQ[iq].as_ptr().add(d + 12));
                        vst1q_f32(
                            out_ptr.add(d + 12),
                            vmulq_f32(out3, inv_s_vec),
                        );
                        d += 16;
                    }
                    for j in np..head_dim {
                        *out_ptr.add(j) = VKQ[iq][j] * inv_s;
                    }
                }
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn flash_attn_causal_tiled(
    q_batch: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    output: &mut [f32],
    n_q: usize,
    kv_offset: usize,
    head_dim: usize,
    scale: f32,
) {
    // Fallback: process each Q separately
    for iq in 0..n_q {
        let q = &q_batch[iq * head_dim..(iq + 1) * head_dim];
        let out = &mut output[iq * head_dim..(iq + 1) * head_dim];
        let kv_len = kv_offset + iq + 1;
        let k = &k_cache[kv_offset * head_dim..kv_len * head_dim];
        let v = &v_cache[kv_offset * head_dim..kv_len * head_dim];
        flash_attn_f32(q, k, v, None, out, head_dim, iq + 1, scale);
    }
}

/// Multi-head causal tiled flash attention for batch prefill
/// Parallelizes across heads using thread pool
pub fn flash_attn_multihead_causal_tiled(
    q_batch: &[f32],    // [n_q, n_heads, head_dim]
    k_cache: &[f32],    // [n_kv_heads, max_seq, head_dim]
    v_cache: &[f32],    // [n_kv_heads, max_seq, head_dim]
    output: &mut [f32], // [n_q, n_heads, head_dim]
    n_q: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_offset: usize, // Starting position in KV cache
    scale: f32,
) {
    use crate::backend::thread_pool::parallel_stealing_raw;

    // Work data for parallel execution
    #[repr(C)]
    struct WorkData {
        q_batch: usize,
        k_cache: usize,
        v_cache: usize,
        output: usize,
        n_q: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        kv_offset: usize,
        scale: f32,
    }

    let work = WorkData {
        q_batch: q_batch.as_ptr() as usize,
        k_cache: k_cache.as_ptr() as usize,
        v_cache: v_cache.as_ptr() as usize,
        output: output.as_mut_ptr() as usize,
        n_q,
        n_heads,
        n_kv_heads,
        head_dim,
        kv_offset,
        scale,
    };

    unsafe fn work_fn(h: usize, _tid: usize, data: *const u8) {
        let work = &*(data as *const WorkData);
        let q_batch = std::slice::from_raw_parts(
            work.q_batch as *const f32,
            work.n_q * work.n_heads * work.head_dim,
        );
        let k_cache = std::slice::from_raw_parts(
            work.k_cache as *const f32,
            work.n_kv_heads * (work.kv_offset + work.n_q) * work.head_dim,
        );
        let v_cache = std::slice::from_raw_parts(
            work.v_cache as *const f32,
            work.n_kv_heads * (work.kv_offset + work.n_q) * work.head_dim,
        );
        let output = std::slice::from_raw_parts_mut(
            work.output as *mut f32,
            work.n_q * work.n_heads * work.head_dim,
        );

        let kv_head_idx = h * work.n_kv_heads / work.n_heads;
        let kv_len = work.kv_offset + work.n_q;

        // Get K/V cache for this head
        let k_head = &k_cache[kv_head_idx * kv_len * work.head_dim
            ..(kv_head_idx + 1) * kv_len * work.head_dim];
        let v_head = &v_cache[kv_head_idx * kv_len * work.head_dim
            ..(kv_head_idx + 1) * kv_len * work.head_dim];

        // Process directly without extra allocation
        // Output for this head (temporary buffer)
        let head_out_size = work.n_q * work.head_dim;
        let mut out_head = vec![0.0f32; head_out_size];

        // Direct flash attention without q_head allocation
        flash_attn_causal_tiled_direct(
            q_batch,
            work.n_heads,
            h,
            work.head_dim,
            k_head,
            v_head,
            &mut out_head,
            work.n_q,
            work.kv_offset,
            work.scale,
        );

        // Write back to output (interleaved format)
        for iq in 0..work.n_q {
            let src_offset = iq * work.head_dim;
            let dst_offset =
                iq * work.n_heads * work.head_dim + h * work.head_dim;
            output[dst_offset..dst_offset + work.head_dim].copy_from_slice(
                &out_head[src_offset..src_offset + work.head_dim],
            );
        }
    }

    unsafe {
        parallel_stealing_raw(
            n_heads,
            8,
            work_fn,
            &work as *const _ as *const u8,
        );
    }
}

/// Thread-local scratch buffers for attention (avoid repeated allocation)
#[cfg(target_arch = "aarch64")]
mod attn_scratch {
    use std::cell::UnsafeCell;

    // Maximum supported dimensions
    pub const MAX_HEAD_DIM: usize = 256;
    pub const MAX_Q_TILE: usize = 32;
    pub const MAX_KV_TILE: usize = 64;

    thread_local! {
        // Per-thread scratch buffers (use UnsafeCell for direct mutable access in unsafe context)
        pub static Q_TILE: UnsafeCell<[f32; MAX_Q_TILE * MAX_HEAD_DIM]> = UnsafeCell::new([0.0f32; MAX_Q_TILE * MAX_HEAD_DIM]);
        pub static KQ: UnsafeCell<[f32; MAX_Q_TILE * MAX_KV_TILE]> = UnsafeCell::new([0.0f32; MAX_Q_TILE * MAX_KV_TILE]);
        pub static VKQ: UnsafeCell<[f32; MAX_Q_TILE * MAX_HEAD_DIM]> = UnsafeCell::new([0.0f32; MAX_Q_TILE * MAX_HEAD_DIM]);
        pub static K_TILE_T: UnsafeCell<[f32; MAX_HEAD_DIM * MAX_KV_TILE]> = UnsafeCell::new([0.0f32; MAX_HEAD_DIM * MAX_KV_TILE]);
        pub static V_TILE: UnsafeCell<[f32; MAX_KV_TILE * MAX_HEAD_DIM]> = UnsafeCell::new([0.0f32; MAX_KV_TILE * MAX_HEAD_DIM]);
    }

    /// Get mutable pointer to a thread-local buffer
    #[inline(always)]
    pub unsafe fn get_q_tile() -> *mut [f32; MAX_Q_TILE * MAX_HEAD_DIM] {
        Q_TILE.with(|p| p.get())
    }

    #[inline(always)]
    pub unsafe fn get_kq() -> *mut [f32; MAX_Q_TILE * MAX_KV_TILE] {
        KQ.with(|p| p.get())
    }

    #[inline(always)]
    pub unsafe fn get_vkq() -> *mut [f32; MAX_Q_TILE * MAX_HEAD_DIM] {
        VKQ.with(|p| p.get())
    }

    #[inline(always)]
    pub unsafe fn get_k_tile_t() -> *mut [f32; MAX_HEAD_DIM * MAX_KV_TILE] {
        K_TILE_T.with(|p| p.get())
    }

    #[inline(always)]
    pub unsafe fn get_v_tile() -> *mut [f32; MAX_KV_TILE * MAX_HEAD_DIM] {
        V_TILE.with(|p| p.get())
    }
}

/// Flash Attention using tiled GEMM approach (based on reference)
/// Phase 1: Q×K^T → KQ matrix (vectorized GEMM)
/// Phase 2: Softmax on KQ rows
/// Phase 3: Score×V → Output (vectorized GEMM)
#[cfg(target_arch = "aarch64")]
pub fn flash_attn_multihead_q_tiled(
    q_batch: &[f32],    // [n_q, n_heads, head_dim]
    k_cache: &[f32],    // [n_kv_heads, max_seq, head_dim]
    v_cache: &[f32],    // [n_kv_heads, max_seq, head_dim]
    output: &mut [f32], // [n_q, n_heads, head_dim]
    n_q: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_offset: usize,
    scale: f32,
) {
    use crate::backend::thread_pool::parallel_stealing_raw;
    use std::arch::aarch64::*;

    let kv_len = kv_offset + n_q;

    #[repr(C)]
    struct WorkData {
        q_batch: usize,
        k_cache: usize,
        v_cache: usize,
        output: usize,
        n_q: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        kv_offset: usize,
        scale: f32,
        kv_len: usize,
    }

    let work = WorkData {
        q_batch: q_batch.as_ptr() as usize,
        k_cache: k_cache.as_ptr() as usize,
        v_cache: v_cache.as_ptr() as usize,
        output: output.as_mut_ptr() as usize,
        n_q,
        n_heads,
        n_kv_heads,
        head_dim,
        kv_offset,
        scale,
        kv_len,
    };

    unsafe fn work_fn(h: usize, _tid: usize, data: *const u8) {
        let work = &*(data as *const WorkData);

        let q_batch = std::slice::from_raw_parts(
            work.q_batch as *const f32,
            work.n_q * work.n_heads * work.head_dim,
        );
        let k_cache = std::slice::from_raw_parts(
            work.k_cache as *const f32,
            work.n_kv_heads * work.kv_len * work.head_dim,
        );
        let v_cache = std::slice::from_raw_parts(
            work.v_cache as *const f32,
            work.n_kv_heads * work.kv_len * work.head_dim,
        );
        let output = std::slice::from_raw_parts_mut(
            work.output as *mut f32,
            work.n_q * work.n_heads * work.head_dim,
        );

        let kv_head_idx = h * work.n_kv_heads / work.n_heads;

        // Get K/V cache for this head
        let k_head = &k_cache[kv_head_idx * work.kv_len * work.head_dim
            ..(kv_head_idx + 1) * work.kv_len * work.head_dim];
        let v_head = &v_cache[kv_head_idx * work.kv_len * work.head_dim
            ..(kv_head_idx + 1) * work.kv_len * work.head_dim];

        // Get thread-local scratch buffers (NO allocation!)
        let q_tile_ptr = attn_scratch::get_q_tile();
        let kq_ptr = attn_scratch::get_kq();
        let vkq_ptr = attn_scratch::get_vkq();
        let k_tile_t_ptr = attn_scratch::get_k_tile_t();
        let v_tile_ptr = attn_scratch::get_v_tile();

        let q_tile = std::slice::from_raw_parts_mut(
            q_tile_ptr as *mut f32,
            Q_TILE_SZ * work.head_dim,
        );
        let kq = std::slice::from_raw_parts_mut(
            kq_ptr as *mut f32,
            Q_TILE_SZ * KV_TILE_SZ,
        );
        let vkq = std::slice::from_raw_parts_mut(
            vkq_ptr as *mut f32,
            Q_TILE_SZ * work.head_dim,
        );
        let k_tile_t = std::slice::from_raw_parts_mut(
            k_tile_t_ptr as *mut f32,
            work.head_dim * KV_TILE_SZ,
        );
        let v_tile = std::slice::from_raw_parts_mut(
            v_tile_ptr as *mut f32,
            KV_TILE_SZ * work.head_dim,
        );

        let q_tile_len = Q_TILE_SZ * work.head_dim;
        let kq_len = Q_TILE_SZ * KV_TILE_SZ;
        let vkq_len = Q_TILE_SZ * work.head_dim;
        let k_tile_t_len = work.head_dim * KV_TILE_SZ;
        let _v_tile_len = KV_TILE_SZ * work.head_dim; // for potential future use

        // Process Q in tiles
        let mut iq = 0;
        while iq < work.n_q {
            let tile_rows = (Q_TILE_SZ).min(work.n_q - iq);

            // Pack Q tile (de-interleave from [n_q, n_heads, head_dim] format)
            for tq in 0..tile_rows {
                let q_idx = iq + tq;
                for d in 0..work.head_dim {
                    q_tile[tq * work.head_dim + d] =
                        q_batch[q_idx * work.n_heads * work.head_dim
                            + h * work.head_dim
                            + d];
                }
            }
            // Zero-pad remaining rows
            for tq in tile_rows..Q_TILE_SZ {
                for d in 0..work.head_dim {
                    q_tile[tq * work.head_dim + d] = 0.0;
                }
            }

            // Online softmax accumulators
            let mut m: [f32; Q_TILE_SZ] = [f32::NEG_INFINITY; Q_TILE_SZ];
            let mut s: [f32; Q_TILE_SZ] = [0.0; Q_TILE_SZ];

            // Initialize VKQ
            for i in 0..vkq_len {
                vkq[i] = 0.0;
            }

            // Process KV in tiles
            let n_kv = work.kv_offset + iq + tile_rows; // Causal limit
            let mut ikv = work.kv_offset;
            while ikv < n_kv {
                let kv_tile = (KV_TILE_SZ).min(n_kv - ikv);

                // Pack K tile (transposed for GEMM: [head_dim, kv_tile])
                for tk in 0..kv_tile {
                    let kv_idx = ikv + tk;
                    for d in 0..work.head_dim {
                        k_tile_t[d * KV_TILE_SZ + tk] =
                            k_head[kv_idx * work.head_dim + d];
                    }
                }

                // Zero-pad remaining K columns
                for tk in kv_tile..KV_TILE_SZ {
                    for d in 0..work.head_dim {
                        k_tile_t[d * KV_TILE_SZ + tk] = 0.0;
                    }
                }

                // Compute KQ = Q_tile × K_tile^T
                for i in 0..kq_len {
                    kq[i] = 0.0;
                }
                simd_gemm(
                    &mut kq[..kq_len],
                    &q_tile[..q_tile_len],
                    &k_tile_t[..k_tile_t_len],
                    Q_TILE_SZ,
                    work.head_dim,
                    KV_TILE_SZ,
                );

                // Apply scale
                let scale_vec = vdupq_n_f32(work.scale);
                for tq in 0..Q_TILE_SZ {
                    let mut tk = 0;
                    while tk + 4 <= KV_TILE_SZ {
                        let val =
                            vld1q_f32(kq.as_ptr().add(tq * KV_TILE_SZ + tk));
                        vst1q_f32(
                            kq.as_mut_ptr().add(tq * KV_TILE_SZ + tk),
                            vmulq_f32(val, scale_vec),
                        );
                        tk += 4;
                    }
                }

                // Pack V tile: [kv_tile, head_dim]
                for tk in 0..kv_tile {
                    let kv_idx = ikv + tk;
                    for d in 0..work.head_dim {
                        v_tile[tk * work.head_dim + d] =
                            v_head[kv_idx * work.head_dim + d];
                    }
                }

                // Pack V tile for GEMM: [kv_tile, head_dim]
                for tk in 0..kv_tile {
                    let kv_idx = ikv + tk;
                    for d in 0..work.head_dim {
                        v_tile[tk * work.head_dim + d] =
                            v_head[kv_idx * work.head_dim + d];
                    }
                }

                // Apply causal mask to KQ: set invalid entries to -inf
                // This allows us to use simd_gemm for V accumulation
                for tq in 0..tile_rows {
                    let q_idx = iq + tq;
                    let kv_end_for_q = work.kv_offset + q_idx + 1;

                    // Mask out KV positions after q_idx
                    for tk in 0..kv_tile {
                        let kv_pos = ikv + tk;
                        if kv_pos >= kv_end_for_q {
                            kq[tq * KV_TILE_SZ + tk] = f32::NEG_INFINITY;
                        }
                    }
                }
                // Zero-pad remaining Q rows
                for tq_pad in tile_rows..Q_TILE_SZ {
                    for tk in 0..KV_TILE_SZ {
                        kq[tq_pad * KV_TILE_SZ + tk] = f32::NEG_INFINITY;
                    }
                }

                // Process each Q row in the tile for softmax
                for tq in 0..tile_rows {
                    // Find max in KQ row
                    let mut row_max = f32::NEG_INFINITY;
                    for tk in 0..kv_tile {
                        if kq[tq * KV_TILE_SZ + tk] > row_max {
                            row_max = kq[tq * KV_TILE_SZ + tk];
                        }
                    }

                    // Skip if all masked
                    if row_max == f32::NEG_INFINITY {
                        continue;
                    }

                    // Online softmax update
                    let m_old = m[tq];
                    if row_max > m[tq] {
                        m[tq] = row_max;
                    }

                    let m_scale = fast_expf(m_old - m[tq]);

                    // Compute softmax for this row
                    let mut row_sum = 0.0f32;
                    for tk in 0..kv_tile {
                        if kq[tq * KV_TILE_SZ + tk] != f32::NEG_INFINITY {
                            kq[tq * KV_TILE_SZ + tk] =
                                fast_expf(kq[tq * KV_TILE_SZ + tk] - m[tq]);
                            row_sum += kq[tq * KV_TILE_SZ + tk];
                        } else {
                            kq[tq * KV_TILE_SZ + tk] = 0.0; // Set masked to 0 for GEMM
                        }
                    }

                    // Scale VKQ by m_scale
                    let m_scale_vec = vdupq_n_f32(m_scale);
                    let mut d = 0;
                    while d + 4 <= work.head_dim {
                        let val =
                            vld1q_f32(vkq.as_ptr().add(tq * work.head_dim + d));
                        vst1q_f32(
                            vkq.as_mut_ptr().add(tq * work.head_dim + d),
                            vmulq_f32(val, m_scale_vec),
                        );
                        d += 4;
                    }

                    s[tq] = s[tq] * m_scale + row_sum;
                }

                // Set masked KQ entries to 0 for remaining Q rows
                for tq_pad in tile_rows..Q_TILE_SZ {
                    for tk in 0..KV_TILE_SZ {
                        kq[tq_pad * KV_TILE_SZ + tk] = 0.0;
                    }
                }

                // Accumulate: VKQ += softmax(KQ) * V using simd_gemm
                // This is much faster than the scalar loop above
                simd_gemm(
                    vkq,
                    kq,
                    v_tile,
                    Q_TILE_SZ,
                    KV_TILE_SZ,
                    work.head_dim,
                );

                ikv += kv_tile;
            }

            // Normalize and write output
            for tq in 0..tile_rows {
                let q_idx = iq + tq;
                let inv_s = 1.0 / s[tq];
                let inv_s_vec = vdupq_n_f32(inv_s);

                let dst_offset =
                    q_idx * work.n_heads * work.head_dim + h * work.head_dim;
                let mut d = 0;
                while d + 4 <= work.head_dim {
                    let val =
                        vld1q_f32(vkq.as_ptr().add(tq * work.head_dim + d));
                    vst1q_f32(
                        output.as_mut_ptr().add(dst_offset + d),
                        vmulq_f32(val, inv_s_vec),
                    );
                    d += 4;
                }
                for d in d..work.head_dim {
                    output[dst_offset + d] =
                        vkq[tq * work.head_dim + d] * inv_s;
                }
            }

            iq += tile_rows;
        }
    }

    unsafe {
        parallel_stealing_raw(
            n_heads,
            8,
            work_fn,
            &work as *const _ as *const u8,
        );
    }
}

/// Direct causal flash attention without Q rearrangement
/// Q is in interleaved format: [n_q, n_heads, head_dim]
#[cfg(target_arch = "aarch64")]
fn flash_attn_causal_tiled_direct(
    q_batch: &[f32], // [n_q, n_heads, head_dim]
    n_heads: usize,
    head_idx: usize,
    head_dim: usize,
    k_cache: &[f32],    // [n_kv, head_dim]
    v_cache: &[f32],    // [n_kv, head_dim]
    output: &mut [f32], // [n_q, head_dim]
    n_q: usize,
    kv_offset: usize,
    scale: f32,
) {
    use std::arch::aarch64::*;

    unsafe {
        let np = head_dim & !15;

        // Process Q in tiles
        for iq_start in (0..n_q).step_by(Q_TILE_SZ) {
            let iq_end = (iq_start + Q_TILE_SZ).min(n_q);
            let tile_q = iq_end - iq_start;

            // Per-Q accumulators
            let mut M: [f32; Q_TILE_SZ] = [f32::NEG_INFINITY; Q_TILE_SZ];
            let mut S: [f32; Q_TILE_SZ] = [0.0; Q_TILE_SZ];

            // VKQ accumulator - use fixed-size arrays to avoid heap allocation
            // For head_dim <= 128, use fixed-size array on stack
            let mut VKQ_fixed: [[f32; 128]; Q_TILE_SZ] =
                [[0.0; 128]; Q_TILE_SZ];
            // For larger head_dim, we still need heap allocation
            let mut VKQ_large: Vec<Vec<f32>> = if head_dim > 128 {
                (0..tile_q).map(|_| vec![0.0f32; head_dim]).collect()
            } else {
                Vec::new()
            };

            // Maximum KV length for this tile
            let max_kv_for_tile = kv_offset + iq_end;

            // Process KV in tiles
            for ikv_start in (kv_offset..max_kv_for_tile).step_by(KV_TILE_SZ) {
                let ikv_end = (ikv_start + KV_TILE_SZ).min(max_kv_for_tile);

                for iq in 0..tile_q {
                    let q_idx = iq_start + iq;
                    let q_kv_end = kv_offset + q_idx + 1;

                    if ikv_start >= q_kv_end {
                        continue;
                    }

                    let valid_kv_start = ikv_start;
                    let valid_kv_end = ikv_end.min(q_kv_end);

                    // Q pointer - interleaved format
                    let q_ptr = q_batch
                        .as_ptr()
                        .add(q_idx * n_heads * head_dim + head_idx * head_dim);

                    for ikv in valid_kv_start..valid_kv_end {
                        let k_ptr = k_cache.as_ptr().add(ikv * head_dim);

                        // NEON dot product
                        let mut sum0 = vdupq_n_f32(0.0);
                        let mut sum1 = vdupq_n_f32(0.0);
                        let mut sum2 = vdupq_n_f32(0.0);
                        let mut sum3 = vdupq_n_f32(0.0);

                        let mut d = 0;
                        while d < np {
                            let qv0 = vld1q_f32(q_ptr.add(d));
                            let kv0 = vld1q_f32(k_ptr.add(d));
                            let qv1 = vld1q_f32(q_ptr.add(d + 4));
                            let kv1 = vld1q_f32(k_ptr.add(d + 4));
                            let qv2 = vld1q_f32(q_ptr.add(d + 8));
                            let kv2 = vld1q_f32(k_ptr.add(d + 8));
                            let qv3 = vld1q_f32(q_ptr.add(d + 12));
                            let kv3 = vld1q_f32(k_ptr.add(d + 12));

                            sum0 = vmlaq_f32(sum0, qv0, kv0);
                            sum1 = vmlaq_f32(sum1, qv1, kv1);
                            sum2 = vmlaq_f32(sum2, qv2, kv2);
                            sum3 = vmlaq_f32(sum3, qv3, kv3);
                            d += 16;
                        }

                        sum0 = vaddq_f32(sum0, sum1);
                        sum2 = vaddq_f32(sum2, sum3);
                        sum0 = vaddq_f32(sum0, sum2);
                        let mut kq = vaddvq_f32(sum0);

                        for j in np..head_dim {
                            kq += *q_ptr.add(j) * *k_ptr.add(j);
                        }

                        let kq = kq * scale;

                        // Online softmax update
                        let m_old = M[iq];
                        let m_scale: f32;
                        let k_vs: f32;

                        if kq > M[iq] {
                            M[iq] = kq;
                            m_scale = fast_expf(m_old - M[iq]);
                            k_vs = 1.0;
                        } else {
                            m_scale = 1.0;
                            k_vs = fast_expf(kq - M[iq]);
                        }

                        let v_ptr = v_cache.as_ptr().add(ikv * head_dim);
                        let m_scale_vec = vdupq_n_f32(m_scale);
                        let k_vs_vec = vdupq_n_f32(k_vs);

                        // Get pointer to VKQ row (use fixed or large based on head_dim)
                        let out_ptr = if head_dim <= 128 {
                            VKQ_fixed[iq].as_mut_ptr()
                        } else {
                            VKQ_large[iq].as_mut_ptr()
                        };

                        let mut d = 0;
                        while d < np {
                            let out0 = vld1q_f32(out_ptr.add(d));
                            let vv0 = vld1q_f32(v_ptr.add(d));
                            vst1q_f32(
                                out_ptr.add(d),
                                vmlaq_f32(
                                    vmulq_f32(out0, m_scale_vec),
                                    vv0,
                                    k_vs_vec,
                                ),
                            );

                            let out1 = vld1q_f32(out_ptr.add(d + 4));
                            let vv1 = vld1q_f32(v_ptr.add(d + 4));
                            vst1q_f32(
                                out_ptr.add(d + 4),
                                vmlaq_f32(
                                    vmulq_f32(out1, m_scale_vec),
                                    vv1,
                                    k_vs_vec,
                                ),
                            );

                            let out2 = vld1q_f32(out_ptr.add(d + 8));
                            let vv2 = vld1q_f32(v_ptr.add(d + 8));
                            vst1q_f32(
                                out_ptr.add(d + 8),
                                vmlaq_f32(
                                    vmulq_f32(out2, m_scale_vec),
                                    vv2,
                                    k_vs_vec,
                                ),
                            );

                            let out3 = vld1q_f32(out_ptr.add(d + 12));
                            let vv3 = vld1q_f32(v_ptr.add(d + 12));
                            vst1q_f32(
                                out_ptr.add(d + 12),
                                vmlaq_f32(
                                    vmulq_f32(out3, m_scale_vec),
                                    vv3,
                                    k_vs_vec,
                                ),
                            );

                            d += 16;
                        }
                        for j in np..head_dim {
                            let val = if head_dim <= 128 {
                                VKQ_fixed[iq][j]
                            } else {
                                VKQ_large[iq][j]
                            };
                            let new_val = val * m_scale + *v_ptr.add(j) * k_vs;
                            if head_dim <= 128 {
                                VKQ_fixed[iq][j] = new_val;
                            } else {
                                VKQ_large[iq][j] = new_val;
                            }
                        }

                        S[iq] = S[iq] * m_scale + k_vs;
                    }
                }
            }

            // Final normalization and write output
            for iq in 0..tile_q {
                if S[iq] > 0.0 {
                    let inv_s = 1.0 / S[iq];
                    let out_ptr =
                        output.as_mut_ptr().add((iq_start + iq) * head_dim);
                    let inv_s_vec = vdupq_n_f32(inv_s);

                    // Get pointer to VKQ row
                    let vkq_ptr = if head_dim <= 128 {
                        VKQ_fixed[iq].as_ptr()
                    } else {
                        VKQ_large[iq].as_ptr()
                    };

                    let mut d = 0;
                    while d < np {
                        let out0 = vld1q_f32(vkq_ptr.add(d));
                        vst1q_f32(out_ptr.add(d), vmulq_f32(out0, inv_s_vec));
                        let out1 = vld1q_f32(vkq_ptr.add(d + 4));
                        vst1q_f32(
                            out_ptr.add(d + 4),
                            vmulq_f32(out1, inv_s_vec),
                        );
                        let out2 = vld1q_f32(vkq_ptr.add(d + 8));
                        vst1q_f32(
                            out_ptr.add(d + 8),
                            vmulq_f32(out2, inv_s_vec),
                        );
                        let out3 = vld1q_f32(vkq_ptr.add(d + 12));
                        vst1q_f32(
                            out_ptr.add(d + 12),
                            vmulq_f32(out3, inv_s_vec),
                        );
                        d += 16;
                    }
                    for j in np..head_dim {
                        let val = if head_dim <= 128 {
                            VKQ_fixed[iq][j]
                        } else {
                            VKQ_large[iq][j]
                        };
                        *out_ptr.add(j) = val * inv_s;
                    }
                }
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn flash_attn_causal_tiled_direct(
    q_batch: &[f32],
    n_heads: usize,
    head_idx: usize,
    head_dim: usize,
    k_cache: &[f32],
    v_cache: &[f32],
    output: &mut [f32],
    n_q: usize,
    kv_offset: usize,
    scale: f32,
) {
    // Fallback
    for iq in 0..n_q {
        let q = &q_batch[iq * n_heads * head_dim + head_idx * head_dim..]
            [..head_dim];
        let out = &mut output[iq * head_dim..(iq + 1) * head_dim];
        let kv_len = kv_offset + iq + 1;
        let k = &k_cache[kv_offset * head_dim..kv_len * head_dim];
        let v = &v_cache[kv_offset * head_dim..kv_len * head_dim];
        flash_attn_f32(q, k, v, None, out, head_dim, iq + 1, scale);
    }
}

// ============================================================================
// Multi-head Flash Attention for decode
// Processes multiple Q heads sharing the same KV head at once
// ============================================================================

/// Multi-head flash attention with Q8_0 KV cache for decode
/// This processes multiple Q heads that share the same KV head in one pass,
/// allowing KV cache data to be reused in L1/L2 cache
#[cfg(target_arch = "aarch64")]
pub fn flash_attn_q8_0_multihead(
    q_batch: &[f32],       // [n_q_heads, head_dim]
    k_cache: &[BlockQ8_0], // [n_kv, nb_per_row]
    v_cache: &[BlockQ8_0], // [n_kv, nb_per_row]
    n_q_heads: usize,
    n_kv: usize,
    head_dim: usize,
    output: &mut [f32], // [n_q_heads, head_dim]
    scale: f32,
) {
    let nb_per_row = (head_dim + QK8_0 - 1) / QK8_0;
    assert_eq!(q_batch.len(), n_q_heads * head_dim);
    assert_eq!(output.len(), n_q_heads * head_dim);

    unsafe {
        // Per-head accumulators (stack allocated for small head counts)
        let mut M: [f32; 16] = [f32::NEG_INFINITY; 16];
        let mut S: [f32; 16] = [0.0; 16];
        let mut VKQ: [[f32; 128]; 16] = [[0.0; 128]; 16];

        // For head_dim > 128, we'd need heap allocation
        assert!(
            head_dim <= 128,
            "head_dim > 128 not supported in multihead attention"
        );

        // Initialize outputs
        for h in 0..n_q_heads {
            for d in 0..head_dim {
                VKQ[h][d] = 0.0;
            }
        }

        // Process KV cache once for all Q heads
        for i_kv in 0..n_kv {
            // Prefetch next KV rows
            if i_kv + 8 < n_kv {
                use std::arch::asm;
                asm!(
                    "prfm pldl1keep, [{0}]",
                    "prfm pldl1keep, [{1}]",
                    in(reg) k_cache.as_ptr().add((i_kv + 8) * nb_per_row),
                    in(reg) v_cache.as_ptr().add((i_kv + 8) * nb_per_row),
                    options(nomem, preserves_flags)
                );
            }

            let k_row = k_cache.as_ptr().add(i_kv * nb_per_row);
            let v_row = v_cache.as_ptr().add(i_kv * nb_per_row);

            // Compute Q·K scores for all Q heads
            let mut kq_scores: [f32; 16] = [0.0; 16];

            for h in 0..n_q_heads {
                let q_ptr = q_batch.as_ptr().add(h * head_dim);
                let mut kq = 0.0f32;

                // Dequantize K and compute dot product with Q
                for ib in 0..nb_per_row {
                    let k_block = &*k_row.add(ib);
                    let k_scale = fp16_to_fp32(k_block.d);
                    let k_offset = ib * QK8_0;
                    let k_len = (QK8_0).min(head_dim - k_offset);

                    // NEON dot product
                    let mut sum0 = vdupq_n_f32(0.0);
                    let mut sum1 = vdupq_n_f32(0.0);
                    let mut d = 0;
                    while d + 7 < k_len {
                        let qv = vld1q_f32(q_ptr.add(k_offset + d));
                        let kv = vcvtq_f32_s32(vmovl_s16(vld1_s16(
                            k_block.qs.as_ptr().add(d) as *const i16,
                        )));
                        sum0 = vmlaq_f32(sum0, qv, vmulq_n_f32(kv, k_scale));

                        let qv2 = vld1q_f32(q_ptr.add(k_offset + d + 4));
                        let kv2 = vcvtq_f32_s32(vmovl_s16(vld1_s16(
                            k_block.qs.as_ptr().add(d + 4) as *const i16,
                        )));
                        sum1 = vmlaq_f32(sum1, qv2, vmulq_n_f32(kv2, k_scale));
                        d += 8;
                    }
                    sum0 = vaddq_f32(sum0, sum1);
                    kq += vaddvq_f32(sum0);

                    // Remainder
                    for j in d..k_len {
                        kq += *q_ptr.add(k_offset + j)
                            * (k_block.qs[j] as f32 * k_scale);
                    }
                }
                kq_scores[h] = kq * scale;
            }

            // Online softmax update for all Q heads
            for h in 0..n_q_heads {
                let kq = kq_scores[h];
                let m_old = M[h];
                let m_scale: f32;
                let k_vs: f32;

                if kq > M[h] {
                    M[h] = kq;
                    m_scale = fast_expf(m_old - M[h]);
                    k_vs = 1.0;
                } else {
                    m_scale = 1.0;
                    k_vs = fast_expf(kq - M[h]);
                }

                // Scale existing output
                for d in 0..head_dim {
                    VKQ[h][d] *= m_scale;
                }

                // Accumulate V
                for ib in 0..nb_per_row {
                    let v_block = &*v_row.add(ib);
                    let v_scale = fp16_to_fp32(v_block.d) * k_vs;
                    let v_offset = ib * QK8_0;
                    let v_len = (QK8_0).min(head_dim - v_offset);

                    let v_scale_vec = vdupq_n_f32(v_scale);
                    let mut d = 0;
                    while d + 7 < v_len {
                        let vv = vcvtq_f32_s32(vmovl_s16(vld1_s16(
                            v_block.qs.as_ptr().add(d) as *const i16,
                        )));
                        let vv2 = vcvtq_f32_s32(vmovl_s16(vld1_s16(
                            v_block.qs.as_ptr().add(d + 4) as *const i16,
                        )));

                        // Load current VKQ values
                        let vkq0 = vld1q_f32(VKQ[h].as_ptr().add(v_offset + d));
                        let vkq1 =
                            vld1q_f32(VKQ[h].as_ptr().add(v_offset + d + 4));

                        // Accumulate
                        vst1q_f32(
                            VKQ[h].as_mut_ptr().add(v_offset + d),
                            vmlaq_f32(vkq0, vv, v_scale_vec),
                        );
                        vst1q_f32(
                            VKQ[h].as_mut_ptr().add(v_offset + d + 4),
                            vmlaq_f32(vkq1, vv2, v_scale_vec),
                        );
                        d += 8;
                    }
                    for j in d..v_len {
                        VKQ[h][v_offset + j] += v_block.qs[j] as f32 * v_scale;
                    }
                }

                S[h] = S[h] * m_scale + k_vs;
            }
        }

        // Final normalization and write output
        for h in 0..n_q_heads {
            if S[h] > 0.0 {
                let inv_s = 1.0 / S[h];
                for d in 0..head_dim {
                    output[h * head_dim + d] = VKQ[h][d] * inv_s;
                }
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn flash_attn_q8_0_multihead(
    q_batch: &[f32],
    k_cache: &[BlockQ8_0],
    v_cache: &[BlockQ8_0],
    n_q_heads: usize,
    n_kv: usize,
    head_dim: usize,
    output: &mut [f32],
    scale: f32,
) {
    // Fallback: process each head separately
    let nb_per_row = (head_dim + QK8_0 - 1) / QK8_0;
    for h in 0..n_q_heads {
        flash_attn_q8_0(
            &q_batch[h * head_dim..(h + 1) * head_dim],
            k_cache,
            v_cache,
            n_kv,
            head_dim,
            &mut output[h * head_dim..(h + 1) * head_dim],
            scale,
        );
    }
}

// ============================================================================
// Multi-threaded decode Flash Attention (following reference's split KV path)
// ============================================================================

/// Multi-threaded Flash Attention for decode
/// Parallelizes across heads when KV length < 512, or uses split KV otherwise.
/// Follows reference's strategy from ggml_flash_attn_ext_f16
#[cfg(target_arch = "aarch64")]
pub fn flash_attn_decode_parallel(
    q: &[f32],          // [n_heads, head_dim]
    k_cache: &[f32],    // [n_kv_heads, kv_capacity, head_dim]
    v_cache: &[f32],    // [n_kv_heads, kv_capacity, head_dim]
    output: &mut [f32], // [n_heads, head_dim]
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_len: usize, // Current KV length
    kv_capacity: usize,
    scale: f32,
    n_threads: usize,
) {
    use crate::backend::thread_pool::parallel_stealing_raw;
    use std::arch::aarch64::*;

    // For decode, parallelize across heads
    // Each head processes its own KV slice independently

    #[repr(C)]
    struct WorkData {
        q: usize,
        k_cache: usize,
        v_cache: usize,
        output: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        kv_len: usize,
        kv_capacity: usize,
        scale: f32,
    }

    let work = WorkData {
        q: q.as_ptr() as usize,
        k_cache: k_cache.as_ptr() as usize,
        v_cache: v_cache.as_ptr() as usize,
        output: output.as_mut_ptr() as usize,
        n_heads,
        n_kv_heads,
        head_dim,
        kv_len,
        kv_capacity,
        scale,
    };

    unsafe fn work_fn(h: usize, _tid: usize, data: *const u8) {
        let work = &*(data as *const WorkData);

        let q = std::slice::from_raw_parts(
            work.q as *const f32,
            work.n_heads * work.head_dim,
        );
        let k_cache = std::slice::from_raw_parts(
            work.k_cache as *const f32,
            work.n_kv_heads * work.kv_capacity * work.head_dim,
        );
        let v_cache = std::slice::from_raw_parts(
            work.v_cache as *const f32,
            work.n_kv_heads * work.kv_capacity * work.head_dim,
        );
        let output = std::slice::from_raw_parts_mut(
            work.output as *mut f32,
            work.n_heads * work.head_dim,
        );

        let kv_head_idx = h * work.n_kv_heads / work.n_heads;
        let k_head = &k_cache[kv_head_idx * work.kv_capacity * work.head_dim
            ..(kv_head_idx + 1) * work.kv_capacity * work.head_dim];
        let v_head = &v_cache[kv_head_idx * work.kv_capacity * work.head_dim
            ..(kv_head_idx + 1) * work.kv_capacity * work.head_dim];

        let q_head = &q[h * work.head_dim..(h + 1) * work.head_dim];
        let out_head = &mut output[h * work.head_dim..(h + 1) * work.head_dim];

        // Online softmax
        let np = work.head_dim & !15;
        let mut m = f32::NEG_INFINITY;
        let mut s = 0.0f32;

        // Initialize output
        for d in 0..work.head_dim {
            out_head[d] = 0.0;
        }

        for i_kv in 0..work.kv_len {
            let k_row = k_head.as_ptr().add(i_kv * work.head_dim);
            let v_row = v_head.as_ptr().add(i_kv * work.head_dim);

            // Prefetch
            if i_kv + 8 < work.kv_len {
                use std::arch::asm;
                asm!(
                    "prfm pldl1keep, [{0}]",
                    "prfm pldl1keep, [{1}]",
                    in(reg) k_head.as_ptr().add((i_kv + 8) * work.head_dim),
                    in(reg) v_head.as_ptr().add((i_kv + 8) * work.head_dim),
                    options(nomem, preserves_flags)
                );
            }

            // Q·K dot product
            let mut sum0 = vdupq_n_f32(0.0);
            let mut sum1 = vdupq_n_f32(0.0);
            let mut sum2 = vdupq_n_f32(0.0);
            let mut sum3 = vdupq_n_f32(0.0);

            let mut d = 0;
            while d < np {
                let qv0 = vld1q_f32(q_head.as_ptr().add(d));
                let kv0 = vld1q_f32(k_row.add(d));
                let qv1 = vld1q_f32(q_head.as_ptr().add(d + 4));
                let kv1 = vld1q_f32(k_row.add(d + 4));
                let qv2 = vld1q_f32(q_head.as_ptr().add(d + 8));
                let kv2 = vld1q_f32(k_row.add(d + 8));
                let qv3 = vld1q_f32(q_head.as_ptr().add(d + 12));
                let kv3 = vld1q_f32(k_row.add(d + 12));

                sum0 = vmlaq_f32(sum0, qv0, kv0);
                sum1 = vmlaq_f32(sum1, qv1, kv1);
                sum2 = vmlaq_f32(sum2, qv2, kv2);
                sum3 = vmlaq_f32(sum3, qv3, kv3);
                d += 16;
            }

            sum0 = vaddq_f32(sum0, sum1);
            sum2 = vaddq_f32(sum2, sum3);
            sum0 = vaddq_f32(sum0, sum2);
            let mut kq = vaddvq_f32(sum0);

            // Remainder
            for j in np..work.head_dim {
                kq += q_head[j] * *k_row.add(j);
            }

            kq *= work.scale;

            // Online softmax update
            let m_old = m;
            if kq > m {
                m = kq;
            }

            let m_scale = if m_old == f32::NEG_INFINITY {
                0.0
            } else {
                fast_expf(m_old - m)
            };

            let k_vs = if kq > m_old { 1.0 } else { fast_expf(kq - m) };

            // Scale output
            let m_scale_vec = vdupq_n_f32(m_scale);
            d = 0;
            while d + 4 <= work.head_dim {
                let val = vld1q_f32(out_head.as_ptr().add(d));
                vst1q_f32(
                    out_head.as_mut_ptr().add(d),
                    vmulq_f32(val, m_scale_vec),
                );
                d += 4;
            }
            for j in d..work.head_dim {
                out_head[j] *= m_scale;
            }

            // Accumulate V * k_vs
            let k_vs_vec = vdupq_n_f32(k_vs);
            d = 0;
            while d + 4 <= work.head_dim {
                let v_val = vld1q_f32(v_row.add(d));
                let out_val = vld1q_f32(out_head.as_ptr().add(d));
                vst1q_f32(
                    out_head.as_mut_ptr().add(d),
                    vmlaq_f32(out_val, v_val, k_vs_vec),
                );
                d += 4;
            }
            for j in d..work.head_dim {
                out_head[j] += v_row.add(j).read() * k_vs;
            }

            s = s * m_scale + k_vs;
        }

        // Normalize
        if s > 0.0 {
            let inv_s = 1.0 / s;
            let inv_s_vec = vdupq_n_f32(inv_s);
            let mut d = 0;
            while d + 4 <= work.head_dim {
                let val = vld1q_f32(out_head.as_ptr().add(d));
                vst1q_f32(
                    out_head.as_mut_ptr().add(d),
                    vmulq_f32(val, inv_s_vec),
                );
                d += 4;
            }
            for j in d..work.head_dim {
                out_head[j] *= inv_s;
            }
        }
    }

    unsafe {
        parallel_stealing_raw(
            n_heads,
            n_threads.min(n_heads),
            work_fn,
            &work as *const _ as *const u8,
        );
    }
}

// ============================================================================
// F16 KV Cache Flash Attention (fused F32·F16 vec_dot)
// ============================================================================

const Q_TILE_SZ_F16: usize = 16;
const KV_TILE_SZ_F16: usize = 32;

/// Multi-head causal flash attention with F16 KV cache
/// Uses fused F32·F16 vec_dot via NEON fcvtl instruction
/// No global F16→F32 conversion - converts in small batches during vec_dot
#[cfg(target_arch = "aarch64")]
pub fn flash_attn_multihead_causal_tiled_f16(
    q_batch: &[f32],       // [n_q, n_heads, head_dim]
    k_cache: &[half::f16], // [n_kv_heads, max_seq, head_dim]
    v_cache: &[half::f16], // [n_kv_heads, max_seq, head_dim]
    output: &mut [f32],    // [n_q, n_heads, head_dim]
    n_q: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_offset: usize,
    scale: f32,
) {
    use crate::backend::thread_pool::parallel_stealing_raw;

    #[repr(C)]
    struct WorkData {
        q_batch: usize,
        k_cache: usize,
        v_cache: usize,
        output: usize,
        n_q: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        kv_offset: usize,
        scale: f32,
    }

    let work = WorkData {
        q_batch: q_batch.as_ptr() as usize,
        k_cache: k_cache.as_ptr() as usize,
        v_cache: v_cache.as_ptr() as usize,
        output: output.as_mut_ptr() as usize,
        n_q,
        n_heads,
        n_kv_heads,
        head_dim,
        kv_offset,
        scale,
    };

    unsafe fn work_fn(h: usize, _tid: usize, data: *const u8) {
        let work = &*(data as *const WorkData);
        let q_batch = std::slice::from_raw_parts(
            work.q_batch as *const f32,
            work.n_q * work.n_heads * work.head_dim,
        );
        let k_cache = std::slice::from_raw_parts(
            work.k_cache as *const half::f16,
            work.n_kv_heads * (work.kv_offset + work.n_q) * work.head_dim,
        );
        let v_cache = std::slice::from_raw_parts(
            work.v_cache as *const half::f16,
            work.n_kv_heads * (work.kv_offset + work.n_q) * work.head_dim,
        );
        let output = std::slice::from_raw_parts_mut(
            work.output as *mut f32,
            work.n_q * work.n_heads * work.head_dim,
        );

        let kv_head_idx = h * work.n_kv_heads / work.n_heads;
        let kv_len = work.kv_offset + work.n_q;

        // Get K/V cache for this head
        let k_head = &k_cache[kv_head_idx * kv_len * work.head_dim
            ..(kv_head_idx + 1) * kv_len * work.head_dim];
        let v_head = &v_cache[kv_head_idx * kv_len * work.head_dim
            ..(kv_head_idx + 1) * kv_len * work.head_dim];

        // Output for this head - use fixed-size stack array for typical head_dim
        let head_out_size = work.n_q * work.head_dim;

        // For typical sizes (n_q <= 16, head_dim <= 128), use stack array
        if head_out_size <= 16 * 128 {
            let mut out_head: [f32; 16 * 128] = [0.0; 16 * 128];

            flash_attn_causal_tiled_direct_f16(
                q_batch,
                work.n_heads,
                h,
                work.head_dim,
                k_head,
                v_head,
                &mut out_head[..head_out_size],
                work.n_q,
                work.kv_offset,
                work.scale,
            );

            // Write back to output (interleaved format)
            for iq in 0..work.n_q {
                let src_offset = iq * work.head_dim;
                let dst_offset =
                    iq * work.n_heads * work.head_dim + h * work.head_dim;
                output[dst_offset..dst_offset + work.head_dim].copy_from_slice(
                    &out_head[src_offset..src_offset + work.head_dim],
                );
            }
        } else {
            // Fallback to heap for large sizes
            let mut out_head = vec![0.0f32; head_out_size];

            flash_attn_causal_tiled_direct_f16(
                q_batch,
                work.n_heads,
                h,
                work.head_dim,
                k_head,
                v_head,
                &mut out_head,
                work.n_q,
                work.kv_offset,
                work.scale,
            );

            // Write back to output (interleaved format)
            for iq in 0..work.n_q {
                let src_offset = iq * work.head_dim;
                let dst_offset =
                    iq * work.n_heads * work.head_dim + h * work.head_dim;
                output[dst_offset..dst_offset + work.head_dim].copy_from_slice(
                    &out_head[src_offset..src_offset + work.head_dim],
                );
            }
        }
    }

    unsafe {
        parallel_stealing_raw(
            n_heads,
            8,
            work_fn,
            &work as *const _ as *const u8,
        );
    }
}

/// Core tiled flash attention with F16 KV cache
/// Converts F16→F32 in small batches during vec_dot (no global conversion)
#[cfg(target_arch = "aarch64")]
fn flash_attn_causal_tiled_direct_f16(
    q_batch: &[f32], // [n_q, n_heads, head_dim]
    n_heads: usize,
    head_idx: usize,
    head_dim: usize,
    k_cache: &[half::f16], // [n_kv, head_dim]
    v_cache: &[half::f16], // [n_kv, head_dim]
    output: &mut [f32],    // [n_q, head_dim]
    n_q: usize,
    kv_offset: usize,
    scale: f32,
) {
    use std::arch::aarch64::*;

    unsafe {
        let np = head_dim & !15;

        // Process Q in tiles
        for iq_start in (0..n_q).step_by(Q_TILE_SZ_F16) {
            let iq_end = (iq_start + Q_TILE_SZ_F16).min(n_q);
            let tile_q = iq_end - iq_start;

            // Per-Q accumulators (stack allocated)
            let mut M: [f32; Q_TILE_SZ_F16] =
                [f32::NEG_INFINITY; Q_TILE_SZ_F16];
            let mut S: [f32; Q_TILE_SZ_F16] = [0.0; Q_TILE_SZ_F16];

            // VKQ accumulator - fixed-size stack array for head_dim <= 128
            let mut VKQ: [[f32; 128]; Q_TILE_SZ_F16] =
                [[0.0; 128]; Q_TILE_SZ_F16];

            // Maximum KV length for this tile
            let max_kv_for_tile = kv_offset + iq_end;

            // Process KV in tiles
            for ikv_start in
                (kv_offset..max_kv_for_tile).step_by(KV_TILE_SZ_F16)
            {
                let ikv_end = (ikv_start + KV_TILE_SZ_F16).min(max_kv_for_tile);

                for iq in 0..tile_q {
                    let q_idx = iq_start + iq;
                    let q_kv_end = kv_offset + q_idx + 1;

                    if ikv_start >= q_kv_end {
                        continue;
                    }

                    let valid_kv_start = ikv_start;
                    let valid_kv_end = ikv_end.min(q_kv_end);

                    // Q pointer - interleaved format
                    let q_ptr = q_batch
                        .as_ptr()
                        .add(q_idx * n_heads * head_dim + head_idx * head_dim);

                    for ikv in valid_kv_start..valid_kv_end {
                        let k_ptr = k_cache.as_ptr().add(ikv * head_dim);
                        let v_ptr = v_cache.as_ptr().add(ikv * head_dim);

                        // Fused F32·F16 dot product using fcvtl
                        let mut sum0 = vdupq_n_f32(0.0);
                        let mut sum1 = vdupq_n_f32(0.0);
                        let mut sum2 = vdupq_n_f32(0.0);
                        let mut sum3 = vdupq_n_f32(0.0);

                        let mut d = 0;
                        while d < np {
                            // Load 4 F32 Q values
                            let qv0 = vld1q_f32(q_ptr.add(d));
                            let qv1 = vld1q_f32(q_ptr.add(d + 4));
                            let qv2 = vld1q_f32(q_ptr.add(d + 8));
                            let qv3 = vld1q_f32(q_ptr.add(d + 12));

                            // Load 4 F16 K values and convert to F32 via fcvtl
                            let kv0 = vld1q_f16_to_f32(k_ptr.add(d));
                            let kv1 = vld1q_f16_to_f32(k_ptr.add(d + 4));
                            let kv2 = vld1q_f16_to_f32(k_ptr.add(d + 8));
                            let kv3 = vld1q_f16_to_f32(k_ptr.add(d + 12));

                            sum0 = vmlaq_f32(sum0, qv0, kv0);
                            sum1 = vmlaq_f32(sum1, qv1, kv1);
                            sum2 = vmlaq_f32(sum2, qv2, kv2);
                            sum3 = vmlaq_f32(sum3, qv3, kv3);
                            d += 16;
                        }

                        // Reduce sums
                        let sum = vaddq_f32(
                            vaddq_f32(sum0, sum1),
                            vaddq_f32(sum2, sum3),
                        );
                        let mut kq = vaddvq_f32(sum);

                        // Tail handling
                        while d < head_dim {
                            let q_val = *q_ptr.add(d);
                            let k_val = (*k_ptr.add(d)).to_f32();
                            kq += q_val * k_val;
                            d += 1;
                        }

                        kq *= scale;

                        // Online softmax update
                        let m_old = M[iq];
                        if kq > m_old {
                            // New maximum found - scale existing accumulator
                            M[iq] = kq;
                            let m_scale = (m_old - kq).exp();
                            S[iq] = S[iq] * m_scale + 1.0;

                            // Scale existing VKQ
                            for j in 0..head_dim {
                                VKQ[iq][j] *= m_scale;
                            }

                            // Add current V contribution (weight = 1.0 for new max)
                            let mut j = 0;
                            while j < np {
                                let vv0 = vld1q_f16_to_f32(v_ptr.add(j));
                                let out0 = vld1q_f32(VKQ[iq].as_ptr().add(j));
                                vst1q_f32(
                                    VKQ[iq].as_mut_ptr().add(j),
                                    vaddq_f32(out0, vv0),
                                );

                                let vv1 = vld1q_f16_to_f32(v_ptr.add(j + 4));
                                let out1 =
                                    vld1q_f32(VKQ[iq].as_ptr().add(j + 4));
                                vst1q_f32(
                                    VKQ[iq].as_mut_ptr().add(j + 4),
                                    vaddq_f32(out1, vv1),
                                );

                                let vv2 = vld1q_f16_to_f32(v_ptr.add(j + 8));
                                let out2 =
                                    vld1q_f32(VKQ[iq].as_ptr().add(j + 8));
                                vst1q_f32(
                                    VKQ[iq].as_mut_ptr().add(j + 8),
                                    vaddq_f32(out2, vv2),
                                );

                                let vv3 = vld1q_f16_to_f32(v_ptr.add(j + 12));
                                let out3 =
                                    vld1q_f32(VKQ[iq].as_ptr().add(j + 12));
                                vst1q_f32(
                                    VKQ[iq].as_mut_ptr().add(j + 12),
                                    vaddq_f32(out3, vv3),
                                );
                                j += 16;
                            }
                            // Tail
                            while j < head_dim {
                                let v_val = (*v_ptr.add(j)).to_f32();
                                VKQ[iq][j] += v_val;
                                j += 1;
                            }
                        } else {
                            let k_vs = (kq - M[iq]).exp();
                            S[iq] += k_vs;

                            // Accumulate V * k_vs with fused F16→F32
                            let k_vs_vec = vdupq_n_f32(k_vs);
                            let mut j = 0;
                            while j < np {
                                // Load F16 V and convert to F32
                                let vv0 = vld1q_f16_to_f32(v_ptr.add(j));
                                let out0 = vld1q_f32(VKQ[iq].as_ptr().add(j));
                                vst1q_f32(
                                    VKQ[iq].as_mut_ptr().add(j),
                                    vmlaq_f32(out0, vv0, k_vs_vec),
                                );

                                let vv1 = vld1q_f16_to_f32(v_ptr.add(j + 4));
                                let out1 =
                                    vld1q_f32(VKQ[iq].as_ptr().add(j + 4));
                                vst1q_f32(
                                    VKQ[iq].as_mut_ptr().add(j + 4),
                                    vmlaq_f32(out1, vv1, k_vs_vec),
                                );

                                let vv2 = vld1q_f16_to_f32(v_ptr.add(j + 8));
                                let out2 =
                                    vld1q_f32(VKQ[iq].as_ptr().add(j + 8));
                                vst1q_f32(
                                    VKQ[iq].as_mut_ptr().add(j + 8),
                                    vmlaq_f32(out2, vv2, k_vs_vec),
                                );

                                let vv3 = vld1q_f16_to_f32(v_ptr.add(j + 12));
                                let out3 =
                                    vld1q_f32(VKQ[iq].as_ptr().add(j + 12));
                                vst1q_f32(
                                    VKQ[iq].as_mut_ptr().add(j + 12),
                                    vmlaq_f32(out3, vv3, k_vs_vec),
                                );
                                j += 16;
                            }
                            // Tail
                            while j < head_dim {
                                let v_val = (*v_ptr.add(j)).to_f32();
                                VKQ[iq][j] += v_val * k_vs;
                                j += 1;
                            }
                        }
                    }
                }
            }

            // Normalize and write output
            for iq in 0..tile_q {
                let inv_s = 1.0 / S[iq];
                let q_idx = iq_start + iq;
                let out_offset = q_idx * head_dim;

                let mut j = 0;
                while j + 4 <= head_dim {
                    let val = vld1q_f32(VKQ[iq].as_ptr().add(j));
                    vst1q_f32(
                        output.as_mut_ptr().add(out_offset + j),
                        vmulq_n_f32(val, inv_s),
                    );
                    j += 4;
                }
                while j < head_dim {
                    output[out_offset + j] = VKQ[iq][j] * inv_s;
                    j += 1;
                }
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn flash_attn_multihead_causal_tiled_f16(
    q_batch: &[f32],
    k_cache: &[half::f16],
    v_cache: &[half::f16],
    output: &mut [f32],
    n_q: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_offset: usize,
    scale: f32,
) {
    // Fallback: convert F16 to F32 and use F32 version
    let kv_len = kv_offset + n_q;
    let k_f32: Vec<f32> = k_cache.iter().map(|&f| f.to_f32()).collect();
    let v_f32: Vec<f32> = v_cache.iter().map(|&f| f.to_f32()).collect();
    flash_attn_multihead_causal_tiled(
        q_batch, &k_f32, &v_f32, output, n_q, n_heads, n_kv_heads, head_dim,
        kv_offset, scale,
    );
}

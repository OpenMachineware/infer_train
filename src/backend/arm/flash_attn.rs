// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

// Flash Attention using online softmax algorithm (NEON optimized)

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

/// FP32 Flash Attention (NEON optimized)
/// Optimized version: compute all Q·K scores first, then accumulate V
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
        // Step 1: Compute all Q·K scores in one pass (better cache utilization)
        let mut scores: Vec<f32> = vec![0.0; n_kv];
        let np = head_dim & !15;

        for i_kv in 0..n_kv {
            let k_row = k.as_ptr().add(i_kv * head_dim);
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

            scores[i_kv] = kq * scale;
        }

        // Step 2: Online softmax with single output accumulation
        let mut m = f32::NEG_INFINITY;
        let mut s = 0.0f32;

        // Initialize output to zero
        for i in 0..head_dim {
            output[i] = 0.0;
        }

        for i_kv in 0..n_kv {
            let mut kq = scores[i_kv];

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

            if kq > m {
                m = kq;
                m_scale = (m_old - m).exp();
                k_vs = 1.0;
            } else {
                m_scale = 1.0;
                k_vs = (kq - m).exp();
            }

            // Scale output and accumulate V (only once per KV)
            let v_row = v.as_ptr().add(i_kv * head_dim);
            let m_scale_vec = vdupq_n_f32(m_scale);
            let k_vs_vec = vdupq_n_f32(k_vs);

            let mut d = 0;
            while d < np {
                // Load, scale, accumulate in one operation
                let out0 = vld1q_f32(output.as_ptr().add(d));
                let vv0 = vld1q_f32(v_row.add(d));
                let scaled_out = vmulq_f32(out0, m_scale_vec);
                vst1q_f32(
                    output.as_mut_ptr().add(d),
                    vmlaq_f32(scaled_out, vv0, k_vs_vec),
                );

                let out1 = vld1q_f32(output.as_ptr().add(d + 4));
                let vv1 = vld1q_f32(v_row.add(d + 4));
                let scaled_out1 = vmulq_f32(out1, m_scale_vec);
                vst1q_f32(
                    output.as_mut_ptr().add(d + 4),
                    vmlaq_f32(scaled_out1, vv1, k_vs_vec),
                );

                let out2 = vld1q_f32(output.as_ptr().add(d + 8));
                let vv2 = vld1q_f32(v_row.add(d + 8));
                let scaled_out2 = vmulq_f32(out2, m_scale_vec);
                vst1q_f32(
                    output.as_mut_ptr().add(d + 8),
                    vmlaq_f32(scaled_out2, vv2, k_vs_vec),
                );

                let out3 = vld1q_f32(output.as_ptr().add(d + 12));
                let vv3 = vld1q_f32(v_row.add(d + 12));
                let scaled_out3 = vmulq_f32(out3, m_scale_vec);
                vst1q_f32(
                    output.as_mut_ptr().add(d + 12),
                    vmlaq_f32(scaled_out3, vv3, k_vs_vec),
                );

                d += 16;
            }
            for j in np..head_dim {
                output[j] = output[j] * m_scale + *v_row.add(j) * k_vs;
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
            m_scale = (m_old - m).exp();
            k_vs = 1.0;
        } else {
            m_scale = 1.0;
            k_vs = (kq - m).exp();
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

            if kq > m {
                m = kq;
                m_scale = (m_old - m).exp();
                k_vs = 1.0;
            } else {
                m_scale = 1.0;
                k_vs = (kq - m).exp();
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
            m_scale = (m_old - m).exp();
            k_vs = 1.0;
        } else {
            m_scale = 1.0;
            k_vs = (kq - m).exp();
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

    unsafe {
        // Step 1: Quantize Q to Q8_0 once (key optimization!)
        let mut q_q8 = vec![BlockQ8_0 { d: 0, qs: [0i8; 32] }; nb_per_row];
        crate::backend::arm::quant::quantize_q8_0(q, &mut q_q8);

        // Step 2: Compute all Q·K scores using Q8_0 × Q8_0 vec_dot
        let mut scores: Vec<f32> = vec![0.0; n_kv];
        for i_kv in 0..n_kv {
            let k_row = &k_cache[i_kv * nb_per_row..(i_kv + 1) * nb_per_row];
            scores[i_kv] =
                crate::backend::arm::vec_dot::vec_dot_q8_0(&q_q8, k_row)
                    * scale;
        }

        // Step 3: Online softmax with V accumulation using vec_mad
        let mut m = f32::NEG_INFINITY;
        let mut s = 0.0f32;

        // Initialize output to zero
        for i in 0..head_dim {
            output[i] = 0.0;
        }

        for i_kv in 0..n_kv {
            let mut kq = scores[i_kv];

            // Online softmax update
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

            // Scale existing output
            for j in 0..head_dim {
                output[j] *= m_scale;
            }

            // Accumulate V using vec_mad (optimized!)
            let v_row = &v_cache[i_kv * nb_per_row..(i_kv + 1) * nb_per_row];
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

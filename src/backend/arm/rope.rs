// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

// Rotary Position Embedding (RoPE) operator (NEON optimized)

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

/// FP32 RoPE (NEON optimized)
#[cfg(target_arch = "aarch64")]
pub fn rope_f32(
    x: &[f32],
    output: &mut [f32],
    pos: usize,
    n_dims: usize,
    head_dim: usize,
    freq_base: f32,
) {
    let n = x.len();
    assert_eq!(n, output.len());
    assert_eq!(n_dims % 2, 0);
    assert!(head_dim % 4 == 0, "head_dim must be multiple of 4 for NEON");

    unsafe {
        // Copy input to output first
        let np = n & !15;
        let mut i = 0;
        while i < np {
            vst1q_f32(output.as_mut_ptr().add(i), vld1q_f32(x.as_ptr().add(i)));
            vst1q_f32(
                output.as_mut_ptr().add(i + 4),
                vld1q_f32(x.as_ptr().add(i + 4)),
            );
            vst1q_f32(
                output.as_mut_ptr().add(i + 8),
                vld1q_f32(x.as_ptr().add(i + 8)),
            );
            vst1q_f32(
                output.as_mut_ptr().add(i + 12),
                vld1q_f32(x.as_ptr().add(i + 12)),
            );
            i += 16;
        }
        for j in np..n {
            output[j] = x[j];
        }

        let n_heads = n / head_dim;
        let half_n_dims = n_dims / 2;

        for h in 0..n_heads {
            let offset = h * head_dim;

            // Process 4 pairs at a time using NEON
            let mut i = 0;
            while i + 3 < half_n_dims {
                let idx0 = offset + i;
                let idx1 = offset + i + half_n_dims;

                // Compute frequencies for 4 pairs
                let mut freqs = [0.0f32; 4];
                for k in 0..4 {
                    let freq_dim = (i + k) as f32;
                    freqs[k] = freq_base.powf(-2.0 * freq_dim / n_dims as f32);
                }
                let theta0 = pos as f32 * freqs[0];
                let theta1 = pos as f32 * freqs[1];
                let theta2 = pos as f32 * freqs[2];
                let theta3 = pos as f32 * freqs[3];

                let cos_sin = [
                    theta0.cos(),
                    theta0.sin(),
                    theta1.cos(),
                    theta1.sin(),
                    theta2.cos(),
                    theta2.sin(),
                    theta3.cos(),
                    theta3.sin(),
                ];

                // Load x values
                let x0 = vld1q_f32(x.as_ptr().add(idx0));
                let x1 = vld1q_f32(x.as_ptr().add(idx1));

                // Load cos and sin
                let cos_v = vld1q_f32(cos_sin.as_ptr()); // [cos0, sin0, cos1, sin1]
                let sin_v = vld1q_f32(cos_sin.as_ptr().add(4)); // [cos2, sin2, cos3, sin3]

                // Rearrange cos and sin
                // cos_vec = [cos0, cos0, cos1, cos1]
                // sin_vec = [sin0, sin0, sin1, sin1]
                let cos0 = vgetq_lane_f32(cos_v, 0);
                let cos1 = vgetq_lane_f32(cos_v, 2);
                let sin0 = vgetq_lane_f32(cos_v, 1);
                let sin1 = vgetq_lane_f32(cos_v, 3);

                let cos2 = vgetq_lane_f32(sin_v, 0);
                let cos3 = vgetq_lane_f32(sin_v, 2);
                let sin2 = vgetq_lane_f32(sin_v, 1);
                let sin3 = vgetq_lane_f32(sin_v, 3);

                // Process 2 pairs at a time
                let cos_vec_01 = vdupq_n_f32(cos0);
                let cos_vec_01b = vdupq_n_f32(cos1);
                let sin_vec_01 = vdupq_n_f32(sin0);
                let sin_vec_01b = vdupq_n_f32(sin1);

                // output[idx0] = x0 * cos - x1 * sin
                // output[idx1] = x0 * sin + x1 * cos
                let x0_01 = vld1q_f32(x.as_ptr().add(idx0));
                let x1_01 = vld1q_f32(x.as_ptr().add(idx1));

                let out0_01 = vsubq_f32(
                    vmulq_f32(x0_01, cos_vec_01),
                    vmulq_f32(x1_01, sin_vec_01),
                );
                let out1_01 = vaddq_f32(
                    vmulq_f32(x0_01, sin_vec_01),
                    vmulq_f32(x1_01, cos_vec_01),
                );

                vst1q_f32(output.as_mut_ptr().add(idx0), out0_01);
                vst1q_f32(output.as_mut_ptr().add(idx1), out1_01);

                // Next pair
                let cos_vec_23 = vdupq_n_f32(cos2);
                let cos_vec_23b = vdupq_n_f32(cos3);
                let sin_vec_23 = vdupq_n_f32(sin2);
                let sin_vec_23b = vdupq_n_f32(sin3);

                let x0_23 = vld1q_f32(x.as_ptr().add(idx0 + 4));
                let x1_23 = vld1q_f32(x.as_ptr().add(idx1 + 4));

                let out0_23 = vsubq_f32(
                    vmulq_f32(x0_23, cos_vec_23),
                    vmulq_f32(x1_23, sin_vec_23),
                );
                let out1_23 = vaddq_f32(
                    vmulq_f32(x0_23, sin_vec_23),
                    vmulq_f32(x1_23, cos_vec_23),
                );

                vst1q_f32(output.as_mut_ptr().add(idx0 + 4), out0_23);
                vst1q_f32(output.as_mut_ptr().add(idx1 + 4), out1_23);

                i += 8;
            }

            // Handle remainder
            for j in i..half_n_dims {
                let idx0 = offset + j;
                let idx1 = offset + j + half_n_dims;
                if idx1 >= n {
                    break;
                }

                let freq_dim = j as f32;
                let freq = freq_base.powf(-2.0 * freq_dim / n_dims as f32);
                let theta = pos as f32 * freq;
                let cos_theta = theta.cos();
                let sin_theta = theta.sin();

                let x0 = x[idx0];
                let x1 = x[idx1];

                output[idx0] = x0 * cos_theta - x1 * sin_theta;
                output[idx1] = x0 * sin_theta + x1 * cos_theta;
            }
        }
    }
}

/// In-place RoPE (NEON optimized)
#[cfg(target_arch = "aarch64")]
pub fn rope_f32_inplace(
    x: &mut [f32],
    pos: usize,
    n_dims: usize,
    head_dim: usize,
    freq_base: f32,
) {
    let n = x.len();
    assert_eq!(n_dims % 2, 0);
    assert!(head_dim % 4 == 0, "head_dim must be multiple of 4 for NEON");

    unsafe {
        let n_heads = n / head_dim;
        let half_n_dims = n_dims / 2;

        for h in 0..n_heads {
            let offset = h * head_dim;

            // Process 4 pairs at a time using NEON
            let mut i = 0;
            while i + 3 < half_n_dims {
                let idx0 = offset + i;
                let idx1 = offset + i + half_n_dims;

                // Compute frequencies for 4 pairs
                let mut freqs = [0.0f32; 4];
                for k in 0..4 {
                    let freq_dim = (i + k) as f32;
                    freqs[k] = freq_base.powf(-2.0 * freq_dim / n_dims as f32);
                }
                let theta0 = pos as f32 * freqs[0];
                let theta1 = pos as f32 * freqs[1];
                let theta2 = pos as f32 * freqs[2];
                let theta3 = pos as f32 * freqs[3];

                let cos0 = theta0.cos();
                let sin0 = theta0.sin();
                let cos1 = theta1.cos();
                let sin1 = theta1.sin();
                let cos2 = theta2.cos();
                let sin2 = theta2.sin();
                let cos3 = theta3.cos();
                let sin3 = theta3.sin();

                // Process 4 pairs
                let x0 = x[idx0];
                let x1 = x[idx1];
                x[idx0] = x0 * cos0 - x1 * sin0;
                x[idx1] = x0 * sin0 + x1 * cos0;

                let x0 = x[idx0 + 1];
                let x1 = x[idx1 + 1];
                x[idx0 + 1] = x0 * cos1 - x1 * sin1;
                x[idx1 + 1] = x0 * sin1 + x1 * cos1;

                let x0 = x[idx0 + 2];
                let x1 = x[idx1 + 2];
                x[idx0 + 2] = x0 * cos2 - x1 * sin2;
                x[idx1 + 2] = x0 * sin2 + x1 * cos2;

                let x0 = x[idx0 + 3];
                let x1 = x[idx1 + 3];
                x[idx0 + 3] = x0 * cos3 - x1 * sin3;
                x[idx1 + 3] = x0 * sin3 + x1 * cos3;

                i += 4;
            }

            // Handle remainder
            for j in i..half_n_dims {
                let idx0 = offset + j;
                let idx1 = offset + j + half_n_dims;
                if idx1 >= n {
                    break;
                }

                let freq_dim = j as f32;
                let freq = freq_base.powf(-2.0 * freq_dim / n_dims as f32);
                let theta = pos as f32 * freq;
                let cos_theta = theta.cos();
                let sin_theta = theta.sin();

                let x0 = x[idx0];
                let x1 = x[idx1];

                x[idx0] = x0 * cos_theta - x1 * sin_theta;
                x[idx1] = x0 * sin_theta + x1 * cos_theta;
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn rope_f32(
    x: &[f32],
    output: &mut [f32],
    pos: usize,
    n_dims: usize,
    head_dim: usize,
    freq_base: f32,
) {
    let n = x.len();
    assert_eq!(n, output.len());
    assert_eq!(n_dims % 2, 0);

    output.copy_from_slice(x);

    let n_heads = n / head_dim;

    for h in 0..n_heads {
        let offset = h * head_dim;
        let half_n_dims = n_dims / 2;
        for i in 0..half_n_dims {
            let idx0 = offset + i;
            let idx1 = offset + i + half_n_dims;
            if idx1 >= n {
                break;
            }

            let freq_dim = i as f32;
            let freq = freq_base.powf(-2.0 * freq_dim / n_dims as f32);
            let theta = pos as f32 * freq;
            let cos_theta = theta.cos();
            let sin_theta = theta.sin();

            let x0 = x[idx0];
            let x1 = x[idx1];

            output[idx0] = x0 * cos_theta - x1 * sin_theta;
            output[idx1] = x0 * sin_theta + x1 * cos_theta;
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn rope_f32_inplace(
    x: &mut [f32],
    pos: usize,
    n_dims: usize,
    head_dim: usize,
    freq_base: f32,
) {
    let n = x.len();
    assert_eq!(n_dims % 2, 0);

    let n_heads = n / head_dim;

    for h in 0..n_heads {
        let offset = h * head_dim;
        let half_n_dims = n_dims / 2;

        for i in 0..half_n_dims {
            let idx0 = offset + i;
            let idx1 = offset + i + half_n_dims;
            if idx1 >= n {
                break;
            }

            let freq_dim = i as f32;
            let freq = freq_base.powf(-2.0 * freq_dim / n_dims as f32);
            let theta = pos as f32 * freq;
            let cos_theta = theta.cos();
            let sin_theta = theta.sin();

            let x0 = x[idx0];
            let x1 = x[idx1];

            x[idx0] = x0 * cos_theta - x1 * sin_theta;
            x[idx1] = x0 * sin_theta + x1 * cos_theta;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rope() {
        let head_dim = 64;
        let n_heads = 2;
        let n = head_dim * n_heads;
        let n_dims = 64;

        let x = vec![1.0f32; n];
        let mut output = vec![0.0f32; n];

        rope_f32(&x, &mut output, 0, n_dims, head_dim, 10000.0);

        for i in 0..n {
            assert!((output[i] - 1.0).abs() < 0.1);
        }

        rope_f32(&x, &mut output, 100, n_dims, head_dim, 10000.0);

        assert!((output[0] - 1.0).abs() > 0.1);
    }
}

// ============================================================================
// Optimized batch RoPE with precomputed cos/sin tables
// ============================================================================

/// Precomputed RoPE cos/sin tables for a range of positions
/// This avoids expensive powf and trig calculations in the hot path
pub struct RopeTables {
    /// Cosine values: [max_pos][half_dim]
    pub cos: Vec<Vec<f32>>,
    /// Sine values: [max_pos][half_dim]
    pub sin: Vec<Vec<f32>>,
    /// Frequency values: [half_dim]
    pub freqs: Vec<f32>,
    pub half_dim: usize,
}

impl RopeTables {
    /// Precompute RoPE tables for a range of positions
    pub fn new(max_pos: usize, n_dims: usize, freq_base: f32) -> Self {
        let half_dim = n_dims / 2;
        let mut freqs = vec![0.0f32; half_dim];

        // Precompute frequencies
        for i in 0..half_dim {
            freqs[i] = freq_base.powf(-2.0 * i as f32 / n_dims as f32);
        }

        // Precompute cos/sin for each position
        let mut cos = vec![vec![0.0f32; half_dim]; max_pos];
        let mut sin = vec![vec![0.0f32; half_dim]; max_pos];

        for pos in 0..max_pos {
            for i in 0..half_dim {
                let theta = pos as f32 * freqs[i];
                cos[pos][i] = theta.cos();
                sin[pos][i] = theta.sin();
            }
        }

        Self { cos, sin, freqs, half_dim }
    }
}

/// Fast in-place RoPE using precomputed tables (NEON optimized)
#[cfg(target_arch = "aarch64")]
pub fn rope_f32_inplace_fast(
    x: &mut [f32],
    pos: usize,
    n_dims: usize,
    head_dim: usize,
    tables: &RopeTables,
) {
    let n = x.len();
    let n_heads = n / head_dim;
    let half_dim = n_dims / 2;

    // Bounds check
    if pos >= tables.cos.len() {
        // Fall back to standard computation
        let freq_base = 10000.0f32; // Default
        rope_f32_inplace(x, pos, n_dims, head_dim, freq_base);
        return;
    }

    let cos_table = &tables.cos[pos];
    let sin_table = &tables.sin[pos];

    unsafe {
        // Process all heads
        for h in 0..n_heads {
            let offset = h * head_dim;

            // Process 4 pairs at a time using NEON
            let mut i = 0;
            while i + 3 < half_dim {
                let idx0 = offset + i;
                let idx1 = offset + i + half_dim;

                // Load cos/sin values
                let cos_v = vld1q_f32(cos_table.as_ptr().add(i));
                let sin_v = vld1q_f32(sin_table.as_ptr().add(i));

                // Load x values (interleaved access pattern)
                let x0 = vld1q_f32(x.as_ptr().add(idx0));
                let x1 = vld1q_f32(x.as_ptr().add(idx1));

                // Compute rotation:
                // out0 = x0 * cos - x1 * sin
                // out1 = x0 * sin + x1 * cos
                let out0 =
                    vsubq_f32(vmulq_f32(x0, cos_v), vmulq_f32(x1, sin_v));
                let out1 =
                    vaddq_f32(vmulq_f32(x0, sin_v), vmulq_f32(x1, cos_v));

                vst1q_f32(x.as_mut_ptr().add(idx0), out0);
                vst1q_f32(x.as_mut_ptr().add(idx1), out1);

                i += 4;
            }

            // Handle remainder
            for j in i..half_dim {
                let idx0 = offset + j;
                let idx1 = offset + j + half_dim;

                let c = cos_table[j];
                let s = sin_table[j];
                let x0 = x[idx0];
                let x1 = x[idx1];

                x[idx0] = x0 * c - x1 * s;
                x[idx1] = x0 * s + x1 * c;
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn rope_f32_inplace_fast(
    x: &mut [f32],
    pos: usize,
    n_dims: usize,
    head_dim: usize,
    tables: &RopeTables,
) {
    let n = x.len();
    let n_heads = n / head_dim;
    let half_dim = n_dims / 2;

    if pos >= tables.cos.len() {
        let freq_base = 10000.0f32;
        rope_f32_inplace(x, pos, n_dims, head_dim, freq_base);
        return;
    }

    let cos_table = &tables.cos[pos];
    let sin_table = &tables.sin[pos];

    for h in 0..n_heads {
        let offset = h * head_dim;

        for i in 0..half_dim {
            let idx0 = offset + i;
            let idx1 = offset + i + half_dim;

            let c = cos_table[i];
            let s = sin_table[i];
            let x0 = x[idx0];
            let x1 = x[idx1];

            x[idx0] = x0 * c - x1 * s;
            x[idx1] = x0 * s + x1 * c;
        }
    }
}

/// Batch RoPE for multiple tokens with position offsets (NEON optimized)
#[cfg(target_arch = "aarch64")]
pub fn rope_batch_inplace(
    x: &mut [f32],
    pos_offset: usize,
    n_tokens: usize,
    n_heads: usize,
    head_dim: usize,
    n_dims: usize,
    tables: &RopeTables,
) {
    let half_dim = n_dims / 2;

    for token_idx in 0..n_tokens {
        let pos = pos_offset + token_idx;
        let token_offset = token_idx * n_heads * head_dim;

        // Check if position is in range
        if pos >= tables.cos.len() {
            // Fall back to standard
            for h in 0..n_heads {
                let offset = token_offset + h * head_dim;
                for i in 0..half_dim {
                    let idx0 = offset + i;
                    let idx1 = offset + i + half_dim;
                    let freq =
                        10000.0_f32.powf(-2.0 * i as f32 / n_dims as f32);
                    let theta = pos as f32 * freq;
                    let c = theta.cos();
                    let s = theta.sin();
                    let x0 = x[idx0];
                    let x1 = x[idx1];
                    x[idx0] = x0 * c - x1 * s;
                    x[idx1] = x0 * s + x1 * c;
                }
            }
            continue;
        }

        let cos_table = &tables.cos[pos];
        let sin_table = &tables.sin[pos];

        unsafe {
            // Process all heads for this token
            for h in 0..n_heads {
                let offset = token_offset + h * head_dim;

                let mut i = 0;
                while i + 3 < half_dim {
                    let idx0 = offset + i;
                    let idx1 = offset + i + half_dim;

                    let cos_v = vld1q_f32(cos_table.as_ptr().add(i));
                    let sin_v = vld1q_f32(sin_table.as_ptr().add(i));

                    let x0 = vld1q_f32(x.as_ptr().add(idx0));
                    let x1 = vld1q_f32(x.as_ptr().add(idx1));

                    let out0 =
                        vsubq_f32(vmulq_f32(x0, cos_v), vmulq_f32(x1, sin_v));
                    let out1 =
                        vaddq_f32(vmulq_f32(x0, sin_v), vmulq_f32(x1, cos_v));

                    vst1q_f32(x.as_mut_ptr().add(idx0), out0);
                    vst1q_f32(x.as_mut_ptr().add(idx1), out1);

                    i += 4;
                }

                // Remainder
                for j in i..half_dim {
                    let idx0 = offset + j;
                    let idx1 = offset + j + half_dim;
                    let c = cos_table[j];
                    let s = sin_table[j];
                    let x0 = x[idx0];
                    let x1 = x[idx1];
                    x[idx0] = x0 * c - x1 * s;
                    x[idx1] = x0 * s + x1 * c;
                }
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn rope_batch_inplace(
    x: &mut [f32],
    pos_offset: usize,
    n_tokens: usize,
    n_heads: usize,
    head_dim: usize,
    n_dims: usize,
    tables: &RopeTables,
) {
    let half_dim = n_dims / 2;

    for token_idx in 0..n_tokens {
        let pos = pos_offset + token_idx;
        let token_offset = token_idx * n_heads * head_dim;

        if pos >= tables.cos.len() {
            continue;
        }

        let cos_table = &tables.cos[pos];
        let sin_table = &tables.sin[pos];

        for h in 0..n_heads {
            let offset = token_offset + h * head_dim;

            for i in 0..half_dim {
                let idx0 = offset + i;
                let idx1 = offset + i + half_dim;
                let c = cos_table[i];
                let s = sin_table[i];
                let x0 = x[idx0];
                let x1 = x[idx1];
                x[idx0] = x0 * c - x1 * s;
                x[idx1] = x0 * s + x1 * c;
            }
        }
    }
}

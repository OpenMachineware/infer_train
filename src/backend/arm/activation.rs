// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

// Activation functions with NEON optimization

// Allow unsafe in unsafe functions for NEON intrinsics
#![allow(unused_unsafe)]

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

/// Fast NEON exp approximation (adapted from reference/ARM)
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_expf(x: float32x4_t) -> float32x4_t {
    // All NEON intrinsics require unsafe, wrap in a block
    unsafe {
        let r = vdupq_n_f32(12582912.0);
        let z = vfmaq_f32(r, x, vdupq_n_f32(1.442695f32));
        let n = vsubq_f32(z, r);
        let b = vfmsq_f32(
            vfmsq_f32(x, n, vdupq_n_f32(0.693147f32)),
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

        let c_mask = vreinterpretq_u64_u32(c);
        if vaddvq_u64(c_mask) == 0 {
            return vfmaq_f32(k, j, k);
        }

        let d = vandq_u32(vclezq_f32(n), vdupq_n_u32(2164260864));
        let s1 = vreinterpretq_f32_u32(vaddq_u32(d, vdupq_n_u32(2130706432)));
        let s2 = vreinterpretq_f32_u32(vsubq_u32(e, d));
        vbslq_f32(
            vcagtq_f32(n, vdupq_n_f32(192.0)),
            vmulq_f32(s1, s1),
            vbslq_f32(
                c,
                vmulq_f32(vfmaq_f32(s2, s2, j), s1),
                vfmaq_f32(k, k, j),
            ),
        )
    }
}

/// SiLU (Swish) activation: silu(x) = x / (1 + exp(-x))
/// NEON optimized version
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn silu_f32_neon(x: &[f32], output: &mut [f32]) {
    unsafe {
        let n = x.len();
        let chunks = n / 4;
        let one = vdupq_n_f32(1.0);

        for i in 0..chunks {
            let xi = vld1q_f32(x.as_ptr().add(i * 4));
            let neg_x = vnegq_f32(xi);
            let exp_neg_x = neon_expf(neg_x);
            let denom = vaddq_f32(one, exp_neg_x);
            let result = vdivq_f32(xi, denom);
            vst1q_f32(output.as_mut_ptr().add(i * 4), result);
        }

        // Handle remainder
        for i in (chunks * 4)..n {
            let exp_val = fast_expf(-x[i]);
            output[i] = x[i] / (1.0 + exp_val);
        }
    }
}

/// Fast scalar exp using NEON
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn fast_expf(x: f32) -> f32 {
    unsafe {
        let vec = vdupq_n_f32(x);
        let result = neon_expf(vec);
        vgetq_lane_f32(result, 0)
    }
}

/// In-place SiLU activation (NEON optimized)
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn silu_f32_inplace_neon(x: &mut [f32]) {
    unsafe {
        let n = x.len();
        let chunks = n / 4;
        let one = vdupq_n_f32(1.0);

        for i in 0..chunks {
            let xi = vld1q_f32(x.as_ptr().add(i * 4));
            let neg_x = vnegq_f32(xi);
            let exp_neg_x = neon_expf(neg_x);
            let denom = vaddq_f32(one, exp_neg_x);
            let result = vdivq_f32(xi, denom);
            vst1q_f32(x.as_mut_ptr().add(i * 4), result);
        }

        // Handle remainder
        for i in (chunks * 4)..n {
            let exp_val = fast_expf(-x[i]);
            x[i] = x[i] / (1.0 + exp_val);
        }
    }
}

/// Fused SwiGLU: output = silu(gate) * up (NEON optimized)
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn swiglu_f32_neon(gate: &[f32], up: &[f32], output: &mut [f32]) {
    unsafe {
        let n = gate.len();
        let chunks = n / 4;
        let one = vdupq_n_f32(1.0);

        for i in 0..chunks {
            let gate_i = vld1q_f32(gate.as_ptr().add(i * 4));
            let up_i = vld1q_f32(up.as_ptr().add(i * 4));

            let neg_gate = vnegq_f32(gate_i);
            let exp_neg_gate = neon_expf(neg_gate);
            let denom = vaddq_f32(one, exp_neg_gate);
            let silu = vdivq_f32(gate_i, denom);
            let result = vmulq_f32(silu, up_i);

            vst1q_f32(output.as_mut_ptr().add(i * 4), result);
        }

        // Handle remainder
        for i in (chunks * 4)..n {
            let exp_val = fast_expf(-gate[i]);
            let silu = gate[i] / (1.0 + exp_val);
            output[i] = silu * up[i];
        }
    }
}

// Public wrappers that call NEON versions
#[cfg(target_arch = "aarch64")]
pub fn silu_f32(x: &[f32], output: &mut [f32]) {
    assert_eq!(x.len(), output.len());
    unsafe { silu_f32_neon(x, output) };
}

#[cfg(target_arch = "aarch64")]
pub fn silu_f32_inplace(x: &mut [f32]) {
    unsafe { silu_f32_inplace_neon(x) };
}

#[cfg(target_arch = "aarch64")]
pub fn swiglu_f32(gate: &[f32], up: &[f32], output: &mut [f32]) {
    debug_assert_eq!(gate.len(), up.len());
    debug_assert_eq!(gate.len(), output.len());
    unsafe { swiglu_f32_neon(gate, up, output) };
}

/// In-place SwiGLU: gate = silu(gate) * up
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn swiglu_f32_inplace_neon(gate: &mut [f32], up: &[f32]) {
    unsafe {
        let n = gate.len();
        let chunks = n / 4;
        let one = vdupq_n_f32(1.0);

        for i in 0..chunks {
            let gate_i = vld1q_f32(gate.as_ptr().add(i * 4));
            let up_i = vld1q_f32(up.as_ptr().add(i * 4));

            let neg_gate = vnegq_f32(gate_i);
            let exp_neg_gate = neon_expf(neg_gate);
            let denom = vaddq_f32(one, exp_neg_gate);
            let silu = vdivq_f32(gate_i, denom);
            let result = vmulq_f32(silu, up_i);

            vst1q_f32(gate.as_mut_ptr().add(i * 4), result);
        }

        // Handle remainder
        for i in (chunks * 4)..n {
            let exp_val = fast_expf(-gate[i]);
            let silu = gate[i] / (1.0 + exp_val);
            gate[i] = silu * up[i];
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub fn swiglu_f32_inplace(gate: &mut [f32], up: &[f32]) {
    debug_assert_eq!(gate.len(), up.len());
    unsafe { swiglu_f32_inplace_neon(gate, up) };
}

/// Parallel in-place SwiGLU using rayon
/// gate = silu(gate) * up
#[cfg(target_arch = "aarch64")]
pub fn swiglu_f32_inplace_parallel(gate: &mut [f32], up: &[f32]) {
    use rayon::prelude::*;

    debug_assert_eq!(gate.len(), up.len());
    let n = gate.len();

    // Use parallel chunks for large arrays
    // Each chunk should be at least 4KB to amortize thread overhead
    const MIN_CHUNK_SIZE: usize = 4096;

    if n < MIN_CHUNK_SIZE * 2 {
        // Small array: single-threaded is faster
        unsafe { swiglu_f32_inplace_neon(gate, up) };
        return;
    }

    // Use rayon's parallel iterator for safe parallel mutable access
    gate.par_chunks_mut(MIN_CHUNK_SIZE)
        .zip(up.par_chunks(MIN_CHUNK_SIZE))
        .for_each(|(gate_chunk, up_chunk)| {
            unsafe { swiglu_f32_inplace_neon(gate_chunk, up_chunk) };
        });
}

/// Parallel in-place SwiGLU with row-based parallelism
/// Each row corresponds to one token's intermediate activations
/// gate = silu(gate) * up
#[cfg(target_arch = "aarch64")]
pub fn swiglu_f32_inplace_parallel_rows(
    gate: &mut [f32],
    up: &[f32],
    n_tokens: usize,
    intermediate_size: usize,
) {
    use rayon::prelude::*;

    debug_assert_eq!(gate.len(), up.len());
    debug_assert_eq!(gate.len(), n_tokens * intermediate_size);

    // For small batches, use element-based parallelism
    if n_tokens < 4 {
        unsafe { swiglu_f32_inplace_neon(gate, up) };
        return;
    }

    // Process each token's row in parallel (like llama.cpp)
    gate.par_chunks_mut(intermediate_size)
        .zip(up.par_chunks(intermediate_size))
        .for_each(|(gate_row, up_row)| {
            unsafe { swiglu_f32_inplace_neon(gate_row, up_row) };
        });
}

// Fallback scalar implementations
#[cfg(not(target_arch = "aarch64"))]
pub fn silu_f32(x: &[f32], output: &mut [f32]) {
    let n = x.len();
    assert_eq!(n, output.len());

    for i in 0..n {
        output[i] = x[i] / (1.0 + (-x[i]).exp());
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn silu_f32_inplace(x: &mut [f32]) {
    for i in 0..x.len() {
        x[i] = x[i] / (1.0 + (-x[i]).exp());
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn swiglu_f32(gate: &[f32], up: &[f32], output: &mut [f32]) {
    debug_assert_eq!(gate.len(), up.len());
    debug_assert_eq!(gate.len(), output.len());

    let n = gate.len();
    for i in 0..n {
        let silu = gate[i] / (1.0 + (-gate[i]).exp());
        output[i] = silu * up[i];
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn swiglu_f32_inplace(gate: &mut [f32], up: &[f32]) {
    debug_assert_eq!(gate.len(), up.len());

    for i in 0..gate.len() {
        let silu = gate[i] / (1.0 + (-gate[i]).exp());
        gate[i] = silu * up[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_silu() {
        // Use multiple of 4 elements to test NEON path
        let x = vec![-2.0f32, -1.0, 0.0, 1.0];
        let mut output = vec![0.0f32; 4];

        silu_f32(&x, &mut output);

        // silu(0) = 0
        assert!((output[2]).abs() < 1e-5);
        // silu(1) = 1/(1+exp(-1)) ≈ 0.731
        assert!((output[3] - 0.731).abs() < 0.01);
        // silu(-1) ≈ -0.269
        assert!((output[1] - (-0.269)).abs() < 0.01);
        // silu(-2) ≈ -0.238
        assert!((output[0] - (-0.238)).abs() < 0.02);
    }

    #[test]
    fn test_swiglu() {
        let gate = vec![-1.0f32, 0.0, 1.0, 2.0];
        let up = vec![1.0f32, 2.0, 3.0, 4.0];
        let mut output = vec![0.0f32; 4];

        swiglu_f32(&gate, &up, &mut output);

        // silu(0) = 0, so output[1] = 0 * 2 = 0
        assert!((output[1]).abs() < 1e-5);
        // silu(1) ≈ 0.731, so output[2] ≈ 0.731 * 3 ≈ 2.19
        assert!((output[2] - 2.19).abs() < 0.1);
    }
}

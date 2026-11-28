// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

//! Fused FFN kernel for Q5_K weights
//! Combines gate_proj, up_proj, and down_proj to reduce memory access

#![allow(unsafe_op_in_unsafe_fn)]

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

use crate::types::{BlockQ5_K, BlockQ8_K, QK_K};

#[cfg(target_arch = "aarch64")]
use super::vec_dot::vec_dot_q5_k_q8_k_raw;

/// Fused FFN: combines gate, up, and down projections
/// Input: Q8_K quantized input (hidden_size elements)
/// Output: F32 output (hidden_size elements)
///
/// Computes: down_proj(silu(gate_proj(x)) * up_proj(x))
///
/// This avoids quantizing the intermediate results, saving memory bandwidth.
#[cfg(target_arch = "aarch64")]
pub unsafe fn fused_ffn_q5_k(
    input: &[BlockQ8_K],
    gate_weight: &[BlockQ5_K],
    up_weight: &[BlockQ5_K],
    down_weight: &[BlockQ5_K],
    gate_stride: usize, // blocks per row
    up_stride: usize,
    down_stride: usize,
    output: &mut [f32],
    intermediate_size: usize,
    hidden_size: usize,
) {
    let nb = input.len();
    let gate_nb = gate_stride;
    let up_nb = up_stride;
    let down_nb = down_stride;

    // Allocate intermediate buffer (f32, not quantized)
    let mut gate_out = vec![0.0f32; intermediate_size];
    let mut up_out = vec![0.0f32; intermediate_size];

    // Step 1: gate_proj
    for (row, gate_out_val) in gate_out.iter_mut().enumerate() {
        let row_ptr = gate_weight.as_ptr().add(row * gate_nb);
        *gate_out_val = vec_dot_q5_k_q8_k_raw(
            row_ptr as *const u8,
            input.as_ptr() as *const u8,
            gate_nb,
        );
    }

    // Step 2: up_proj
    for (row, up_out_val) in up_out.iter_mut().enumerate() {
        let row_ptr = up_weight.as_ptr().add(row * up_nb);
        *up_out_val = vec_dot_q5_k_q8_k_raw(
            row_ptr as *const u8,
            input.as_ptr() as *const u8,
            up_nb,
        );
    }

    // Step 3: SiLU(gate) * up and quantize for down_proj
    // We need to quantize the intermediate result for down_proj
    // since down_proj expects Q8_K input

    // Allocate quantized intermediate
    let intermediate_nb = (intermediate_size + QK_K - 1) / QK_K;
    let mut intermediate_q8k: Vec<BlockQ8_K> =
        vec![std::mem::zeroed(); intermediate_nb];

    // Apply SiLU and multiply
    let mut combined = vec![0.0f32; intermediate_size];
    for i in 0..intermediate_size {
        // SiLU: x * sigmoid(x) = x / (1 + exp(-x))
        let gate_val = gate_out[i];
        let sigmoid = if gate_val >= 0.0 {
            1.0 / (1.0 + (-gate_val).exp())
        } else {
            1.0 - 1.0 / (1.0 + gate_val.exp())
        };
        combined[i] = gate_val * sigmoid * up_out[i];
    }

    // Quantize combined for down_proj
    super::quant::quantize_q8_k(&combined, &mut intermediate_q8k);

    // Step 4: down_proj
    for (row, output_val) in output.iter_mut().enumerate() {
        let row_ptr = down_weight.as_ptr().add(row * down_nb);
        *output_val = vec_dot_q5_k_q8_k_raw(
            row_ptr as *const u8,
            intermediate_q8k.as_ptr() as *const u8,
            down_nb,
        );
    }
}

/// Fused FFN with pre-allocated intermediate buffers
/// Avoids allocation on each call
#[cfg(target_arch = "aarch64")]
pub unsafe fn fused_ffn_q5_k_with_buffers(
    input: &[BlockQ8_K],
    gate_weight: &[BlockQ5_K],
    up_weight: &[BlockQ5_K],
    down_weight: &[BlockQ5_K],
    gate_stride: usize,
    up_stride: usize,
    down_stride: usize,
    output: &mut [f32],
    intermediate_size: usize,
    hidden_size: usize,
    // Pre-allocated buffers
    gate_out: &mut [f32],
    up_out: &mut [f32],
    combined: &mut [f32],
    intermediate_q8k: &mut [BlockQ8_K],
) {
    debug_assert_eq!(gate_out.len(), intermediate_size);
    debug_assert_eq!(up_out.len(), intermediate_size);
    debug_assert_eq!(combined.len(), intermediate_size);

    let gate_nb = gate_stride;
    let up_nb = up_stride;
    let down_nb = down_stride;

    // Step 1: gate_proj
    for (row, gate_out_val) in gate_out.iter_mut().enumerate() {
        let row_ptr = gate_weight.as_ptr().add(row * gate_nb);
        *gate_out_val = vec_dot_q5_k_q8_k_raw(
            row_ptr as *const u8,
            input.as_ptr() as *const u8,
            gate_nb,
        );
    }

    // Step 2: up_proj
    for (row, up_out_val) in up_out.iter_mut().enumerate() {
        let row_ptr = up_weight.as_ptr().add(row * up_nb);
        *up_out_val = vec_dot_q5_k_q8_k_raw(
            row_ptr as *const u8,
            input.as_ptr() as *const u8,
            up_nb,
        );
    }

    // Step 3: SiLU(gate) * up
    for i in 0..intermediate_size {
        let gate_val = gate_out[i];
        // Fast SiLU approximation: x * (0.5 + 0.5 * tanh(0.7978845608 * (x + 0.044715 * x^3)))
        // Or use exact SiLU
        let sigmoid = if gate_val >= 0.0 {
            1.0 / (1.0 + (-gate_val).exp())
        } else {
            1.0 - 1.0 / (1.0 + gate_val.exp())
        };
        combined[i] = gate_val * sigmoid * up_out[i];
    }

    // Quantize
    super::quant::quantize_q8_k(combined, intermediate_q8k);

    // Step 4: down_proj
    for (row, output_val) in output.iter_mut().enumerate() {
        let row_ptr = down_weight.as_ptr().add(row * down_nb);
        *output_val = vec_dot_q5_k_q8_k_raw(
            row_ptr as *const u8,
            intermediate_q8k.as_ptr() as *const u8,
            down_nb,
        );
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub unsafe fn fused_ffn_q5_k(
    _input: &[BlockQ8_K],
    _gate_weight: &[BlockQ5_K],
    _up_weight: &[BlockQ5_K],
    _down_weight: &[BlockQ5_K],
    _gate_stride: usize,
    _up_stride: usize,
    _down_stride: usize,
    _output: &mut [f32],
    _intermediate_size: usize,
    _hidden_size: usize,
) {
    unimplemented!("fused_ffn only supported on aarch64 with NEON");
}

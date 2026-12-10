// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

// Standard attention implementation (LLaMA, Qwen, etc.)

use crate::backend::arm::{
    flash_attn::{flash_attn_f32, flash_attn_q8_0_optimized},
    linear, quant,
    rope::rope_f32_inplace,
};
use crate::inference::{LayerWeightNames, QuantFormat, SimpleModel};
use crate::types::{BlockQ8_0, BlockQ8_K, QK_K, QK8_0};

/// Compute standard attention forward pass
///
/// This function handles:
/// - Q/K/V projection from quantized input
/// - Q/K norm (optional)
/// - RoPE
/// - KV cache update
/// - Flash attention
/// - Output projection
///
/// # Arguments
/// * `model` - Model containing weights
/// * `weights` - Layer weight names
/// * `quant_input` - Quantized input for Q/K/V projection
/// * `quant_format` - Quantization format of input
/// * `kv_cache_k` - Key KV cache [layer][head * capacity * head_dim + pos * head_dim]
/// * `kv_cache_v` - Value KV cache
/// * `kv_cache_k_q8` - Quantized key cache (optional)
/// * `kv_cache_v_q8` - Quantized value cache (optional)
/// * `use_quant_kv` - Whether to use quantized KV cache
/// * `kv_capacity` - KV cache capacity
/// * `seq_pos` - Current sequence position
/// * `n_heads` - Number of attention heads
/// * `n_kv_heads` - Number of KV heads
/// * `head_dim` - Head dimension
/// * `hidden_size` - Hidden size (for output)
/// * `rope_freq_base` - RoPE frequency base
/// * `n_threads` - Number of threads for parallel operations
/// * `attn_output_q8k` - Pre-allocated buffer for output projection quantization
/// * `gemv_fn` - Function to execute batch GEMV
/// * `qk_norm_fn` - Function to apply Q/K norm
/// * `add_bias_fn` - Function to add bias
/// * `get_quant_type_fn` - Function to get weight quantization type
///
/// # Returns
/// * Attention output [hidden_size]
#[allow(clippy::too_many_arguments)]
pub fn forward_standard(
    model: &SimpleModel,
    weights: &LayerWeightNames,
    quant_input: &[u8],
    quant_format: QuantFormat,
    in_features: usize,
    kv_cache_k: &mut [Vec<f32>],
    kv_cache_v: &mut [Vec<f32>],
    kv_cache_k_q8: &mut [Vec<BlockQ8_0>],
    kv_cache_v_q8: &mut [Vec<BlockQ8_0>],
    use_quant_kv: bool,
    kv_capacity: usize,
    seq_pos: usize,
    layer_idx: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    hidden_size: usize,
    rope_freq_base: f32,
    n_threads: usize,
    attn_output_q8k: &mut Vec<BlockQ8_K>,
    gemv_fn: impl FnOnce(
        QuantFormat,
        usize,
        &[&str],
        &mut [&mut [f32]],
    ) -> Result<(), String>,
    qk_norm_fn: impl Fn(
        &[f32],
        &str,
        usize,
        usize,
        &mut [f32],
    ) -> Result<(), String>,
    add_bias_fn: impl Fn(&mut [f32], &str) -> Result<(), String>,
) -> Result<Vec<f32>, String> {
    // Allocate output buffers (owned, not borrowed from arena)
    let mut q = vec![0.0f32; n_heads * head_dim];
    let mut k = vec![0.0f32; n_kv_heads * head_dim];
    let mut v = vec![0.0f32; n_kv_heads * head_dim];

    // Batch Q/K/V GEMV
    gemv_fn(
        quant_format,
        in_features,
        &[&weights.attn_q, &weights.attn_k, &weights.attn_v],
        &mut [&mut q, &mut k, &mut v],
    )?;

    // Add Q/K/V bias if present
    add_bias_fn(&mut q, &weights.attn_q_bias)?;
    add_bias_fn(&mut k, &weights.attn_k_bias)?;
    add_bias_fn(&mut v, &weights.attn_v_bias)?;

    // Q/K norm (optional)
    let has_qk_norm = model.get_tensor(&weights.attn_q_norm).is_some()
        && model.get_tensor(&weights.attn_k_norm).is_some();

    if has_qk_norm {
        let mut q_tmp = vec![0.0f32; n_heads * head_dim];
        q_tmp.copy_from_slice(&q);
        qk_norm_fn(&q_tmp, &weights.attn_q_norm, n_heads, head_dim, &mut q)?;

        let mut k_tmp = vec![0.0f32; n_kv_heads * head_dim];
        k_tmp.copy_from_slice(&k);
        qk_norm_fn(&k_tmp, &weights.attn_k_norm, n_kv_heads, head_dim, &mut k)?;
    }

    // RoPE
    rope_f32_inplace(&mut q, seq_pos, head_dim, head_dim, rope_freq_base);
    rope_f32_inplace(&mut k, seq_pos, head_dim, head_dim, rope_freq_base);

    // KV cache update
    let kv_head_offset = seq_pos * head_dim;
    let nb_per_pos = (head_dim + QK8_0 - 1) / QK8_0;

    for h in 0..n_kv_heads {
        let src_offset = h * head_dim;
        let dst_offset = h * kv_capacity * head_dim + kv_head_offset;

        // FP32 cache update
        if !use_quant_kv {
            kv_cache_k[layer_idx][dst_offset..dst_offset + head_dim]
                .copy_from_slice(&k[src_offset..src_offset + head_dim]);
            kv_cache_v[layer_idx][dst_offset..dst_offset + head_dim]
                .copy_from_slice(&v[src_offset..src_offset + head_dim]);
        }

        // Quantized KV cache update
        if use_quant_kv {
            let q8_offset = h * kv_capacity * nb_per_pos + seq_pos * nb_per_pos;

            quant::quantize_q8_0(
                &k[src_offset..src_offset + head_dim],
                &mut kv_cache_k_q8[layer_idx]
                    [q8_offset..q8_offset + nb_per_pos],
            );

            quant::quantize_q8_0(
                &v[src_offset..src_offset + head_dim],
                &mut kv_cache_v_q8[layer_idx]
                    [q8_offset..q8_offset + nb_per_pos],
            );
        }
    }

    // Flash attention
    let mut attn_output = vec![0.0f32; n_heads * head_dim];

    if use_quant_kv {
        for h in 0..n_heads {
            let kv_head_idx = h * n_kv_heads / n_heads;
            let q8_offset = kv_head_idx * kv_capacity * nb_per_pos;

            flash_attn_q8_0_optimized(
                &q[h * head_dim..(h + 1) * head_dim],
                &kv_cache_k_q8[layer_idx]
                    [q8_offset..q8_offset + (seq_pos + 1) * nb_per_pos],
                &kv_cache_v_q8[layer_idx]
                    [q8_offset..q8_offset + (seq_pos + 1) * nb_per_pos],
                seq_pos + 1,
                head_dim,
                &mut attn_output[h * head_dim..(h + 1) * head_dim],
                1.0 / (head_dim as f32).sqrt(),
            );
        }
    } else {
        for h in 0..n_heads {
            let kv_head_idx = h * n_kv_heads / n_heads;
            let k_cache =
                &kv_cache_k[layer_idx][kv_head_idx * kv_capacity * head_dim..];
            let v_cache =
                &kv_cache_v[layer_idx][kv_head_idx * kv_capacity * head_dim..];

            flash_attn_f32(
                &q[h * head_dim..(h + 1) * head_dim],
                &k_cache[..(seq_pos + 1) * head_dim],
                &v_cache[..(seq_pos + 1) * head_dim],
                None,
                &mut attn_output[h * head_dim..(h + 1) * head_dim],
                head_dim,
                seq_pos + 1,
                1.0 / (head_dim as f32).sqrt(),
            );
        }
    }

    // Output projection
    let mut attn_out = vec![0.0f32; hidden_size];

    let tensor =
        model.get_tensor_meta(&weights.attn_output).ok_or_else(|| {
            format!("Weight '{}' not found", &weights.attn_output)
        })?;
    let weight_data =
        model.get_tensor(&weights.attn_output).ok_or_else(|| {
            format!("Weight data '{}' not found", &weights.attn_output)
        })?;
    let stride = tensor.strides.get(1).copied().unwrap_or(0) as usize;

    linear::linear_f32_with_buf(
        &attn_output,
        weight_data,
        tensor.quant_type,
        stride,
        &mut attn_out,
        n_threads,
        attn_output_q8k,
    )?;

    Ok(attn_out)
}

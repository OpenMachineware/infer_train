// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

// Attention implementations for different architectures

mod mla;
mod standard;

pub use mla::forward_mla;
pub use standard::forward_standard;

use crate::inference::LayerWeightNames;

/// Context for attention computation
pub struct AttentionContext<'a> {
    /// Layer weight names
    pub weights: &'a LayerWeightNames,
    /// Current sequence position
    pub seq_pos: usize,
    /// Number of attention heads
    pub n_heads: usize,
    /// Number of KV heads (for GQA)
    pub n_kv_heads: usize,
    /// Head dimension
    pub head_dim: usize,
    /// RoPE frequency base
    pub rope_freq_base: f32,
}

/// Output from attention projection
pub struct AttentionOutput {
    /// Query tensor [n_heads * head_dim]
    pub q: Vec<f32>,
    /// Key tensor [n_kv_heads * head_dim]
    pub k: Vec<f32>,
    /// Value tensor [n_kv_heads * head_dim]
    pub v: Vec<f32>,
}

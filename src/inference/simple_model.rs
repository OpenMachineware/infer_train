// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

// Simple model structure for basic inference

use crate::backend::arm::ArmCpuBackend;
use crate::model::{GGUFFile, GGUFTensorInfo};
use crate::tokenizer::Tokenizer;
use std::collections::HashMap;

/// Attention architecture type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionType {
    /// Standard attention with separate Q, K, V (LLaMA, Qwen, etc.)
    Standard,
    /// Multi-head Latent Attention (DeepSeek V2/V3)
    MLA,
    /// Multi-Query Attention (PaLM)
    MQA,
    /// Grouped-Query Attention (LLaMA-2)
    GQA,
}

/// Pre-computed layer weight names (avoids format! in hot path)
#[derive(Clone)]
pub struct LayerWeightNames {
    pub attn_norm: String,
    pub attn_q: String,
    pub attn_k: String,
    pub attn_v: String,
    pub attn_q_bias: String,
    pub attn_k_bias: String,
    pub attn_v_bias: String,
    pub attn_q_norm: String,
    pub attn_k_norm: String,
    pub attn_output: String,
    pub ffn_norm: String,
    pub ffn_gate: String,
    pub ffn_up: String,
    pub ffn_down: String,
    // MLA-specific fields
    pub attn_kv_a_mqa: String,
    pub attn_kv_b: String,
    pub attn_k_b: String,
    pub attn_v_b: String,
}

impl LayerWeightNames {
    /// Create weight names for a layer based on architecture
    pub fn from_arch(layer_idx: usize, attention_type: AttentionType) -> Self {
        match attention_type {
            AttentionType::Standard
            | AttentionType::GQA
            | AttentionType::MQA => {
                Self {
                    attn_norm: format!("blk.{}.attn_norm.weight", layer_idx),
                    attn_q: format!("blk.{}.attn_q.weight", layer_idx),
                    attn_k: format!("blk.{}.attn_k.weight", layer_idx),
                    attn_v: format!("blk.{}.attn_v.weight", layer_idx),
                    attn_q_bias: format!("blk.{}.attn_q.bias", layer_idx),
                    attn_k_bias: format!("blk.{}.attn_k.bias", layer_idx),
                    attn_v_bias: format!("blk.{}.attn_v.bias", layer_idx),
                    attn_q_norm: format!(
                        "blk.{}.attn_q_norm.weight",
                        layer_idx
                    ),
                    attn_k_norm: format!(
                        "blk.{}.attn_k_norm.weight",
                        layer_idx
                    ),
                    attn_output: format!(
                        "blk.{}.attn_output.weight",
                        layer_idx
                    ),
                    ffn_norm: format!("blk.{}.ffn_norm.weight", layer_idx),
                    ffn_gate: format!("blk.{}.ffn_gate.weight", layer_idx),
                    ffn_up: format!("blk.{}.ffn_up.weight", layer_idx),
                    ffn_down: format!("blk.{}.ffn_down.weight", layer_idx),
                    // MLA fields (empty for standard)
                    attn_kv_a_mqa: String::new(),
                    attn_kv_b: String::new(),
                    attn_k_b: String::new(),
                    attn_v_b: String::new(),
                }
            }
            AttentionType::MLA => {
                Self {
                    attn_norm: format!("blk.{}.attn_norm.weight", layer_idx),
                    // Standard Q weight (MLA has Q separate from KV)
                    attn_q: format!("blk.{}.attn_q.weight", layer_idx),
                    // K/V are not separate in MLA, use kv_a_mqa and kv_b
                    attn_k: String::new(),
                    attn_v: String::new(),
                    attn_q_bias: format!("blk.{}.attn_q.bias", layer_idx),
                    attn_k_bias: String::new(),
                    attn_v_bias: String::new(),
                    attn_q_norm: format!(
                        "blk.{}.attn_q_norm.weight",
                        layer_idx
                    ),
                    attn_k_norm: format!(
                        "blk.{}.attn_k_norm.weight",
                        layer_idx
                    ),
                    attn_output: format!(
                        "blk.{}.attn_output.weight",
                        layer_idx
                    ),
                    ffn_norm: format!("blk.{}.ffn_norm.weight", layer_idx),
                    ffn_gate: format!("blk.{}.ffn_gate.weight", layer_idx),
                    ffn_up: format!("blk.{}.ffn_up.weight", layer_idx),
                    ffn_down: format!("blk.{}.ffn_down.weight", layer_idx),
                    // MLA-specific
                    attn_kv_a_mqa: format!(
                        "blk.{}.attn_kv_a_mqa.weight",
                        layer_idx
                    ),
                    attn_kv_b: format!("blk.{}.attn_kv_b.weight", layer_idx),
                    attn_k_b: format!("blk.{}.attn_k_b.weight", layer_idx),
                    attn_v_b: format!("blk.{}.attn_v_b.weight", layer_idx),
                }
            }
        }
    }
}

/// Simple model holding weights and config
pub struct SimpleModel {
    /// GGUF file reference
    pub gguf: GGUFFile,
    /// Tokenizer
    pub tokenizer: Box<dyn Tokenizer>,
    /// Model config
    pub config: ModelConfig,
    /// CPU backend
    pub backend: ArmCpuBackend,
    /// Tensor name to index mapping (avoids O(n) lookup)
    tensor_index: HashMap<String, usize>,
}

/// Model configuration
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub architecture: String,
    pub attention_type: AttentionType,
    pub n_layers: usize,
    pub hidden_size: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub intermediate_size: usize,
    pub context_length: usize,
    pub rope_freq_base: f32,
    pub rms_norm_eps: f32,
}

impl ModelConfig {
    pub fn from_gguf(gguf: &GGUFFile) -> Self {
        // Try different architecture prefixes
        let arch = gguf
            .get_meta::<String>("general.architecture")
            .unwrap_or_else(|| "llama".to_string());

        let prefix = format!("{}.", arch);

        // Detect attention type from architecture name and tensor names
        let attention_type = Self::detect_attention_type(&arch, gguf);

        // Try to get vocab_size from metadata, fallback to token_embd dimensions
        let vocab_size = gguf
            .get_meta::<u64>(&format!("{}vocab_size", prefix))
            .or_else(|| gguf.get_meta::<u64>("llama.vocab_size"))
            .or_else(|| {
                // Fallback: infer from token_embd.weight dimensions
                // token_embd.weight shape is [hidden_size, vocab_size]
                gguf.tensors
                    .iter()
                    .find(|t| t.name == "token_embd.weight")
                    .and_then(|t| t.dims.get(1).copied())
            })
            .unwrap_or(32000) as usize;

        Self {
            architecture: arch.clone(),
            attention_type,
            n_layers: gguf
                .get_meta::<u64>(&format!("{}block_count", prefix))
                .or_else(|| gguf.get_meta::<u64>("llama.block_count"))
                .unwrap_or(32) as usize,
            hidden_size: gguf
                .get_meta::<u64>(&format!("{}embedding_length", prefix))
                .or_else(|| gguf.get_meta::<u64>("llama.embedding_length"))
                .unwrap_or(4096) as usize,
            n_heads: gguf
                .get_meta::<u64>(&format!("{}attention.head_count", prefix))
                .or_else(|| gguf.get_meta::<u64>("llama.attention.head_count"))
                .unwrap_or(32) as usize,
            n_kv_heads: gguf
                .get_meta::<u64>(&format!("{}attention.head_count_kv", prefix))
                .or_else(|| {
                    gguf.get_meta::<u64>("llama.attention.head_count_kv")
                })
                .unwrap_or(32) as usize,
            head_dim: gguf
                .get_meta::<u64>(&format!("{}attention.key_length", prefix))
                .or_else(|| gguf.get_meta::<u64>("llama.attention.key_length"))
                .or_else(|| {
                    gguf.get_meta::<u64>(&format!(
                        "{}attention.head_dim",
                        prefix
                    ))
                })
                .or_else(|| gguf.get_meta::<u64>("llama.attention.head_dim"))
                .unwrap_or(0) as usize,
            vocab_size,
            intermediate_size: gguf
                .get_meta::<u64>(&format!("{}feed_forward_length", prefix))
                .or_else(|| gguf.get_meta::<u64>("llama.feed_forward_length"))
                .unwrap_or(11008) as usize,
            context_length: gguf
                .get_meta::<u64>(&format!("{}context_length", prefix))
                .or_else(|| gguf.get_meta::<u64>("llama.context_length"))
                .unwrap_or(4096) as usize,
            rope_freq_base: gguf
                .get_meta::<f32>(&format!("{}rope.freq_base", prefix))
                .or_else(|| gguf.get_meta::<f32>("llama.rope.freq_base"))
                .or_else(|| {
                    gguf.get_meta::<f32>(&format!("{}rope_base", prefix))
                })
                .or_else(|| gguf.get_meta::<f32>("llama.rope_base"))
                .unwrap_or(10000.0),
            rms_norm_eps: gguf
                .get_meta::<f32>(&format!(
                    "{}attention.layer_norm_rms_epsilon",
                    prefix
                ))
                .or_else(|| {
                    gguf.get_meta::<f32>(
                        "llama.attention.layer_norm_rms_epsilon",
                    )
                })
                .or_else(|| {
                    gguf.get_meta::<f32>(&format!(
                        "{}attention.layer_norm_epsilon",
                        prefix
                    ))
                })
                .or_else(|| {
                    gguf.get_meta::<f32>("llama.attention.layer_norm_epsilon")
                })
                .unwrap_or(1e-6),
        }
    }

    /// Detect attention type from architecture name and tensor names
    fn detect_attention_type(arch: &str, gguf: &GGUFFile) -> AttentionType {
        // Check for MLA by looking for MLA-specific tensor names
        let has_mla_tensors = gguf.tensors.iter().any(|t| {
            t.name.contains("attn_kv_a_mqa") || t.name.contains("attn_kv_b")
        });

        if has_mla_tensors {
            return AttentionType::MLA;
        }

        // Check architecture name for known MLA architectures
        match arch {
            "deepseek2" | "deepseek3" => AttentionType::MLA,
            _ => AttentionType::Standard,
        }
    }

    pub fn head_dim(&self) -> usize {
        if self.head_dim > 0 {
            self.head_dim
        } else {
            // Fallback: infer from Q weight shape
            // This should not happen if GGUF has key_length metadata
            self.hidden_size / self.n_heads
        }
    }
}

impl SimpleModel {
    /// Load model from GGUF file
    pub fn load(
        path: &str,
        tokenizer: Box<dyn Tokenizer>,
    ) -> Result<Self, String> {
        let gguf = GGUFFile::load(path)?;
        let config = ModelConfig::from_gguf(&gguf);
        let backend = ArmCpuBackend::new(0);

        // Build tensor name to index mapping
        let tensor_index: HashMap<String, usize> = gguf
            .tensors
            .iter()
            .enumerate()
            .map(|(i, t)| (t.name.clone(), i))
            .collect();

        Ok(Self { gguf, tokenizer, config, backend, tensor_index })
    }

    /// Get tokenizer
    pub fn tokenizer(&self) -> &dyn Tokenizer {
        self.tokenizer.as_ref()
    }

    /// Get config
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Get tensor data by name (O(1) lookup)
    pub fn get_tensor(&self, name: &str) -> Option<&[u8]> {
        let idx = self.tensor_index.get(name)?;
        let tensor = self.gguf.tensors.get(*idx)?;
        let size = GGUFFile::tensor_size(tensor);

        let start = self.gguf.data_offset as usize + tensor.offset as usize;
        Some(&self.gguf.data[start..start + size])
    }

    /// Get tensor metadata by name (O(1) lookup)
    pub fn get_tensor_meta(&self, name: &str) -> Option<&GGUFTensorInfo> {
        let idx = self.tensor_index.get(name)?;
        self.gguf.tensors.get(*idx)
    }

    /// Find tensor by prefix search
    pub fn find_tensor(&self, prefix: &str) -> Option<(&String, &[u8])> {
        for tensor in &self.gguf.tensors {
            if tensor.name.starts_with(prefix) || tensor.name.contains(prefix) {
                let data = self.gguf.get_tensor_data(&tensor.name)?;
                return Some((&tensor.name, data));
            }
        }
        None
    }

    /// Get embedding weights
    pub fn get_embeddings(&self) -> Option<&[u8]> {
        // Try different naming conventions
        for name in
            &["token_embd.weight", "embed_tokens.weight", "embed.weight"]
        {
            if let Some(data) = self.gguf.get_tensor_data(name) {
                return Some(data);
            }
        }
        None
    }

    /// Get output layer weights
    pub fn get_output_weight(&self) -> Option<&[u8]> {
        // Try different naming conventions
        for name in &["output.weight", "lm_head.weight", "token_embd.weight"] {
            if let Some(data) = self.gguf.get_tensor_data(name) {
                return Some(data);
            }
        }
        None
    }

    /// Token embedding lookup (returns hidden states for a single token)
    pub fn embed_token(&self, token_id: u32) -> Option<Vec<f32>> {
        let emb_data = self.get_embeddings()?;
        let hidden_size = self.config.hidden_size;

        // Find embedding tensor info to get quantization type
        let emb_tensor =
            self.gguf.tensors.iter().find(|t| t.name == "token_embd.weight")?;

        match emb_tensor.quant_type {
            crate::types::QuantType::F32 => {
                let offset = (token_id as usize) * hidden_size * 4;
                if offset + hidden_size * 4 > emb_data.len() {
                    return None;
                }
                let bytes = &emb_data[offset..offset + hidden_size * 4];
                Some(
                    bytes
                        .chunks_exact(4)
                        .map(|chunk| {
                            f32::from_le_bytes(chunk.try_into().unwrap())
                        })
                        .collect(),
                )
            }
            crate::types::QuantType::Q6_K => {
                use crate::types::{BlockQ6_K, QK_K};
                let nb = (hidden_size + QK_K - 1) / QK_K;
                let block_size = std::mem::size_of::<BlockQ6_K>();
                let row_offset = (token_id as usize) * nb * block_size;

                if row_offset + nb * block_size > emb_data.len() {
                    return None;
                }

                let mut embedding = vec![0.0f32; hidden_size];
                let block_data =
                    &emb_data[row_offset..row_offset + nb * block_size];

                for i in 0..nb {
                    let block_offset = i * block_size;
                    let block_bytes =
                        &block_data[block_offset..block_offset + block_size];
                    crate::backend::arm::dequant::dequant_q6_k(
                        block_bytes,
                        &mut embedding[i * QK_K..],
                        QK_K.min(hidden_size - i * QK_K),
                    );
                }

                Some(embedding)
            }
            crate::types::QuantType::Q5_K => {
                use crate::types::{BlockQ5_K, QK_K};
                let nb = (hidden_size + QK_K - 1) / QK_K;
                let block_size = std::mem::size_of::<BlockQ5_K>();
                let row_offset = (token_id as usize) * nb * block_size;

                if row_offset + nb * block_size > emb_data.len() {
                    return None;
                }

                let mut embedding = vec![0.0f32; hidden_size];
                let block_data =
                    &emb_data[row_offset..row_offset + nb * block_size];

                for i in 0..nb {
                    let block_offset = i * block_size;
                    let block_bytes =
                        &block_data[block_offset..block_offset + block_size];
                    crate::backend::arm::dequant::dequant_q5_k(
                        block_bytes,
                        &mut embedding[i * QK_K..],
                        QK_K.min(hidden_size - i * QK_K),
                    );
                }

                Some(embedding)
            }
            _ => None, // Unsupported quantization type
        }
    }

    /// List all tensor names
    pub fn list_tensors(&self) -> Vec<&str> {
        self.gguf.tensors.iter().map(|t| t.name.as_str()).collect()
    }

    /// Print tensor summary
    pub fn print_tensor_summary(&self) {
        // Print first layer tensors with dimensions
        println!("\nLayer 0 tensors:");
        for tensor in &self.gguf.tensors {
            if tensor.name.starts_with("blk.0.") {
                println!(
                    "  {}: {:?}, dims={:?}",
                    tensor.name, tensor.quant_type, tensor.dims
                );
            }
        }

        // Print special tensors with strides
        println!("\nSpecial tensors (with strides):");
        for tensor in &self.gguf.tensors {
            if !tensor.name.starts_with("blk.") {
                println!(
                    "  {}: {:?}, dims={:?}, strides={:?}",
                    tensor.name, tensor.quant_type, tensor.dims, tensor.strides
                );
            }
        }

        // Print weight dimension analysis for key tensors
        println!("\n=== Weight Dimension Analysis ===");
        let key_patterns = [
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
            "blk.0.attn_output.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight",
            "output.weight",
        ];

        for pattern in &key_patterns {
            if let Some(tensor) =
                self.gguf.tensors.iter().find(|t| t.name == *pattern)
            {
                println!(
                    "  {}: dims={:?}, strides={:?}, quant={:?}",
                    pattern, tensor.dims, tensor.strides, tensor.quant_type
                );
                if tensor.dims.len() == 2 {
                    println!(
                        "    -> Assuming [out_features, in_features] = [{}, {}]",
                        tensor.dims[0], tensor.dims[1]
                    );
                }
            }
        }

        // Group by quantization type
        let mut quant_groups: std::collections::HashMap<String, Vec<String>> =
            std::collections::HashMap::new();

        for tensor in &self.gguf.tensors {
            let qname = format!("{:?}", tensor.quant_type);
            quant_groups.entry(qname).or_default().push(tensor.name.clone());
        }

        println!("\nTensors by quantization type:");
        for qtype in &["Q4_K", "Q5_K", "Q6_K", "IQ4_XS", "F32"] {
            if let Some(tensors) = quant_groups.get(*qtype) {
                println!("  {}: {} tensors", qtype, tensors.len());
                if tensors.len() <= 25 {
                    for t in tensors {
                        println!("    - {}", t);
                    }
                }
            }
        }
    }
}

// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

// Forward executor for CPU inference

use std::cell::RefCell;

use crate::backend::arm::{
    activation::{
        silu_f32_inplace, swiglu_f32_inplace, swiglu_f32_inplace_parallel_rows,
    },
    flash_attn::{
        flash_attn_f16, flash_attn_multihead_causal_tiled_f16,
        flash_attn_q8_0_optimized,
    },
    linear, quant, rms_norm,
    rope::rope_f32_inplace,
};
use crate::inference::{
    AttentionType, LayerDebugState, LayerWeightNames, QuantFormat,
    QuantizedInput, QuantizedInputBatch, SimpleModel, quantize_input_batch,
    quantize_input_to,
};
use crate::types::*;

/// Repacked weight formats for interleaved GEMM
#[cfg(target_arch = "aarch64")]
#[derive(Clone)]
#[allow(non_camel_case_types)]
enum RepackedWeight {
    // Q8_K-based formats (256 elements per block)
    Q4_K(Vec<BlockQ4_Kx8>),
    Q5_K(Vec<BlockQ5_Kx8>),
    Q6_K(Vec<BlockQ6_Kx8>),
    // Q8_0-based formats (32 elements per block)
    Q4_0(Vec<BlockQ4_0x4>),
    IQ4_NL(Vec<BlockIQ4NLx8>),
}

// Timing macro for profiling (compile with --features profile)
#[cfg(feature = "profile")]
macro_rules! time_op {
    ($name:expr, $block:block) => {{
        let start = std::time::Instant::now();
        let result = $block;
        log::debug!(
            "[PROFILE] {}: {:.2} ms",
            $name,
            start.elapsed().as_secs_f64() * 1000.0
        );
        result
    }};
}

#[cfg(not(feature = "profile"))]
#[allow(unused_macros)]
macro_rules! time_op {
    ($name:expr, $block:block) => {
        $block
    };
}

/// Timing statistics for an operation
#[derive(Clone, Debug, Default)]
pub struct OpTiming {
    pub name: String,
    pub count: usize,
    pub total_us: u64,
    pub min_us: u64,
    pub max_us: u64,
}

impl OpTiming {
    pub fn avg_us(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.total_us as f64 / self.count as f64
        }
    }
}

/// Timing statistics collector
#[derive(Clone, Debug, Default)]
pub struct TimingStats {
    pub ops: std::collections::HashMap<String, OpTiming>,
}

impl TimingStats {
    pub fn record(&mut self, name: &str, us: u64) {
        let entry = self.ops.entry(name.to_string()).or_insert_with(|| {
            OpTiming { name: name.to_string(), ..Default::default() }
        });
        entry.count += 1;
        entry.total_us += us;
        entry.min_us =
            if entry.min_us == 0 { us } else { entry.min_us.min(us) };
        entry.max_us = entry.max_us.max(us);
    }

    pub fn print_summary(&self) {
        let mut ops: Vec<_> = self.ops.values().collect();
        ops.sort_by(|a, b| b.total_us.cmp(&a.total_us));

        println!("\n=== Operation Timing Summary ===");
        println!(
            "{:<30} {:>8} {:>10} {:>10} {:>10} {:>10}",
            "Operation", "Count", "Total(ms)", "Avg(us)", "Min(us)", "Max(us)"
        );
        println!("{}", "-".repeat(80));

        let mut total_ms = 0.0;
        for op in ops {
            println!(
                "{:<30} {:>8} {:>10.2} {:>10.1} {:>10} {:>10}",
                op.name,
                op.count,
                op.total_us as f64 / 1000.0,
                op.avg_us(),
                op.min_us,
                op.max_us
            );
            total_ms += op.total_us as f64 / 1000.0;
        }
        println!("{}", "-".repeat(80));
        println!("{:<30} {:>8} {:>10.2} ms", "TOTAL", "", total_ms);
    }
}

/// Forward executor for single-token generation
pub struct ForwardExecutor {
    pub model: SimpleModel,
    /// KV cache type (F16 or Q8_0)
    pub(crate) kv_cache_type: KvCacheType,
    /// F16 KV cache: [layer][position][head][dim] stored as f16 values
    pub(crate) kv_cache_k: Vec<Vec<half::f16>>,
    pub(crate) kv_cache_v: Vec<Vec<half::f16>>,
    /// Q8_0 KV cache: [layer][position][block] for quantized format
    pub(crate) kv_cache_k_q8: Vec<Vec<crate::types::BlockQ8_0>>,
    pub(crate) kv_cache_v_q8: Vec<Vec<crate::types::BlockQ8_0>>,
    pub(crate) kv_capacity: usize,
    pub seq_pos: usize,
    pub(crate) quant_buf: QuantizedInput,
    /// Batch quantized input buffer for prefill
    quant_buf_batch: QuantizedInputBatch,
    pub(crate) arena: crate::memory::ComputeArena,
    hidden_buf: Vec<f32>,
    /// Batch hidden buffer for prefill: [n_tokens * hidden_size]
    hidden_buf_batch: Vec<f32>,
    pub logits_buf: Vec<f32>,
    pub n_threads: usize,
    pub n_threads_batch: usize,
    /// Pre-computed weight names for each layer
    layer_weights: Vec<LayerWeightNames>,
    /// Pre-allocated batch buffers (avoid arena allocation during forward_layer_batch)
    batch_q: Vec<f32>,
    batch_k: Vec<f32>,
    batch_v: Vec<f32>,
    batch_q_normed: Vec<f32>,
    batch_k_normed: Vec<f32>,
    batch_attn_output: Vec<f32>,
    batch_gate: Vec<f32>,
    batch_up: Vec<f32>,
    /// Pre-allocated transient buffers for batch forward (avoid per-layer allocation)
    batch_normed_attn: Vec<f32>,
    batch_attn_out: Vec<f32>,
    batch_normed_ffn: Vec<f32>,
    batch_ffn_out: Vec<f32>,
    /// Debug mode: output intermediate states
    pub debug_mode: bool,
    /// Debug output for each layer
    pub debug_states: Vec<LayerDebugState>,
    /// Timing statistics (enabled by enable_timing())
    timing: RefCell<Option<TimingStats>>,
    /// Graph executor for batch GEMV (reduces sync overhead)
    gemv_graph: crate::inference::decode_graph::GemvGraph,
    /// Reusable GraphExecutor for barrier-synchronized GEMV (avoids per-call allocation)
    graph_executor: crate::backend::thread_pool::GraphExecutor,
    /// Pre-allocated quantization buffer for attention output (output projection)
    pub(crate) attn_output_q8k: Vec<BlockQ8_K>,
    /// Pre-allocated quantization buffer for gate (down projection)
    gate_q8k: Vec<BlockQ8_K>,
    /// Layer execution context for batch GEMV
    layer_exec: crate::inference::layer_graph::TwoPhaseLayerExec,
    /// Cached repacked weights for interleaved GEMM (key: weight name)
    #[cfg(target_arch = "aarch64")]
    repacked_weights:
        std::cell::RefCell<std::collections::HashMap<String, RepackedWeight>>,
    /// Cached repacked input for interleaved GEMM (key: (in_features, n_tokens))
    /// Avoids redundant repack when gate and up projections share the same input
    #[cfg(target_arch = "aarch64")]
    repacked_input: std::cell::RefCell<
        std::collections::HashMap<
            (usize, usize),
            Vec<crate::types::BlockQ8_Kx4>,
        >,
    >,
    /// Pre-allocated interleaved input buffer for fused quantization
    /// Size: max_tokens/4 * max_features/256 * sizeof(BlockQ8_Kx4)
    #[cfg(target_arch = "aarch64")]
    fused_quant_buf: Vec<crate::types::BlockQ8_Kx4>,
    /// Pre-allocated decode path buffers (avoid per-token allocation)
    decode_q: Vec<f32>,
    decode_k: Vec<f32>,
    decode_v: Vec<f32>,
    decode_attn_output: Vec<f32>,
    decode_attn_out: Vec<f32>,
    decode_q_tmp: Vec<f32>,
    decode_k_tmp: Vec<f32>,
}

impl ForwardExecutor {
    pub fn new(model: SimpleModel) -> Self {
        Self::new_with_threads_and_kv_type(model, 0, 0, KvCacheType::default())
    }

    pub fn new_with_threads(
        model: SimpleModel,
        n_threads: usize,
        n_threads_batch: usize,
    ) -> Self {
        Self::new_with_threads_and_kv_type(
            model,
            n_threads,
            n_threads_batch,
            KvCacheType::default(),
        )
    }

    pub fn new_with_kv_type(
        model: SimpleModel,
        kv_cache_type: KvCacheType,
    ) -> Self {
        Self::new_with_threads_and_kv_type(model, 0, 0, kv_cache_type)
    }

    pub fn new_with_threads_and_kv_type(
        model: SimpleModel,
        n_threads: usize,
        n_threads_batch: usize,
        kv_cache_type: KvCacheType,
    ) -> Self {
        let config = model.config().clone();

        // Use optimal_threads() if n_threads is 0
        let n_threads = if n_threads == 0 {
            crate::backend::thread_pool::optimal_threads()
        } else {
            n_threads
        };
        let n_threads_batch = if n_threads_batch == 0 {
            crate::backend::thread_pool::optimal_threads()
        } else {
            n_threads_batch
        };

        let work_size = crate::memory::calculate_work_size(
            config.hidden_size,
            config.intermediate_size,
            config.n_heads,
            config.n_kv_heads,
            config.head_dim(),
            config.vocab_size,
            config.n_layers,
        );

        // Start with small capacity, expand on demand
        let initial_capacity = 512.min(config.context_length);

        // F16 KV cache (default)
        let kv_cache_k =
            vec![
                vec![
                    half::f16::ZERO;
                    config.n_kv_heads * initial_capacity * config.head_dim()
                ];
                config.n_layers
            ];
        let kv_cache_v =
            vec![
                vec![
                    half::f16::ZERO;
                    config.n_kv_heads * initial_capacity * config.head_dim()
                ];
                config.n_layers
            ];

        // Q8_0 KV cache (only used when kv_cache_type == Q8_0)
        let nb_per_pos =
            (config.head_dim() + crate::types::QK8_0 - 1) / crate::types::QK8_0;
        let kv_cache_k_q8 =
            vec![
                vec![
                    crate::types::BlockQ8_0 { d: 0, qs: [0; 32] };
                    config.n_kv_heads * initial_capacity * nb_per_pos
                ];
                config.n_layers
            ];
        let kv_cache_v_q8 =
            vec![
                vec![
                    crate::types::BlockQ8_0 { d: 0, qs: [0; 32] };
                    config.n_kv_heads * initial_capacity * nb_per_pos
                ];
                config.n_layers
            ];

        // Pre-compute layer weight names based on architecture
        let attention_type = config.attention_type;
        let layer_weights: Vec<LayerWeightNames> = (0..config.n_layers)
            .map(|layer_idx| {
                LayerWeightNames::from_arch(layer_idx, attention_type)
            })
            .collect();

        // Pre-allocate batch buffers for max batch size
        // Use 512 as default max_batch to avoid resize during prefill
        let max_batch = 512.min(config.context_length);
        let batch_q =
            vec![0.0f32; max_batch * config.n_heads * config.head_dim()];
        let batch_k =
            vec![0.0f32; max_batch * config.n_kv_heads * config.head_dim()];
        let batch_v =
            vec![0.0f32; max_batch * config.n_kv_heads * config.head_dim()];
        let batch_q_normed =
            vec![0.0f32; max_batch * config.n_heads * config.head_dim()];
        let batch_k_normed =
            vec![0.0f32; max_batch * config.n_kv_heads * config.head_dim()];
        let batch_attn_output =
            vec![0.0f32; max_batch * config.n_heads * config.head_dim()];
        let batch_gate = vec![0.0f32; max_batch * config.intermediate_size];
        let batch_up = vec![0.0f32; max_batch * config.intermediate_size];

        // Pre-allocate transient buffers for batch forward
        let batch_normed_attn = vec![0.0f32; max_batch * config.hidden_size];
        let batch_attn_out = vec![0.0f32; max_batch * config.hidden_size];
        let batch_normed_ffn = vec![0.0f32; max_batch * config.hidden_size];
        let batch_ffn_out = vec![0.0f32; max_batch * config.hidden_size];

        // Pre-allocate quantization buffers for output/down projections
        // attn_output has size hidden_size, gate has size intermediate_size
        let hidden_nb = (config.hidden_size + QK_K - 1) / QK_K;
        let intermediate_nb = (config.intermediate_size + QK_K - 1) / QK_K;
        let attn_output_q8k = vec![unsafe { std::mem::zeroed() }; hidden_nb];
        let gate_q8k = vec![unsafe { std::mem::zeroed() }; intermediate_nb];

        // Pre-allocate fused quantization buffer for interleaved GEMM
        // Size: max_batch/4 * max(hidden_nb, intermediate_nb)
        #[cfg(target_arch = "aarch64")]
        let fused_quant_buf = {
            let max_token_groups = (max_batch + 3) / 4;
            let max_nb = hidden_nb.max(intermediate_nb);
            vec![unsafe { std::mem::zeroed() }; max_token_groups * max_nb]
        };

        Self {
            model,
            kv_cache_type,
            kv_cache_k,
            kv_cache_v,
            kv_cache_k_q8,
            kv_cache_v_q8,
            kv_capacity: initial_capacity,
            seq_pos: 0,
            quant_buf: QuantizedInput::new(),
            quant_buf_batch: QuantizedInputBatch::new(),
            arena: crate::memory::ComputeArena::new(work_size),
            hidden_buf: vec![0.0f32; config.hidden_size],
            hidden_buf_batch: Vec::new(),
            logits_buf: vec![0.0f32; config.vocab_size],
            n_threads,
            n_threads_batch,
            layer_weights,
            batch_q,
            batch_k,
            batch_v,
            batch_q_normed,
            batch_k_normed,
            batch_attn_output,
            batch_gate,
            batch_up,
            batch_normed_attn,
            batch_attn_out,
            batch_normed_ffn,
            batch_ffn_out,
            debug_mode: false,
            debug_states: Vec::new(),
            timing: RefCell::new(None),
            gemv_graph: crate::inference::decode_graph::GemvGraph::new(
                n_threads,
            ),
            graph_executor: crate::backend::thread_pool::GraphExecutor::new(
                n_threads_batch,
            ),
            attn_output_q8k,
            gate_q8k,
            layer_exec: crate::inference::layer_graph::TwoPhaseLayerExec::new(
                n_threads,
            ),
            #[cfg(target_arch = "aarch64")]
            repacked_weights: RefCell::new(std::collections::HashMap::new()),
            #[cfg(target_arch = "aarch64")]
            repacked_input: RefCell::new(std::collections::HashMap::new()),
            #[cfg(target_arch = "aarch64")]
            fused_quant_buf,
            // Decode path buffers
            decode_q: vec![0.0f32; config.n_heads * config.head_dim()],
            decode_k: vec![0.0f32; config.n_kv_heads * config.head_dim()],
            decode_v: vec![0.0f32; config.n_kv_heads * config.head_dim()],
            decode_attn_output: vec![
                0.0f32;
                config.n_heads * config.head_dim()
            ],
            decode_attn_out: vec![0.0f32; config.hidden_size],
            decode_q_tmp: vec![0.0f32; config.n_heads * config.head_dim()],
            decode_k_tmp: vec![0.0f32; config.n_kv_heads * config.head_dim()],
        }
    }

    /// Enable timing collection
    pub fn enable_timing(&self) {
        *self.timing.borrow_mut() = Some(TimingStats::default());
    }

    /// Get timing statistics
    pub fn timing(&self) -> Option<TimingStats> {
        self.timing.borrow().clone()
    }

    /// Record timing for an operation
    fn time_op(&self, name: &str, us: u64) {
        let mut cell = self.timing.borrow_mut();
        if let Some(ref mut timing) = *cell {
            timing.record(name, us);
        }
    }

    fn ensure_kv_capacity(&mut self) {
        let config = self.model.config();
        if self.seq_pos >= self.kv_capacity {
            let new_capacity =
                (self.kv_capacity * 2).min(config.context_length);
            for layer in 0..config.n_layers {
                self.kv_cache_k[layer].resize(
                    config.n_kv_heads * new_capacity * config.head_dim(),
                    half::f16::ZERO,
                );
                self.kv_cache_v[layer].resize(
                    config.n_kv_heads * new_capacity * config.head_dim(),
                    half::f16::ZERO,
                );

                // Also resize quantized KV cache
                let nb_per_pos = (config.head_dim() + crate::types::QK8_0 - 1)
                    / crate::types::QK8_0;
                self.kv_cache_k_q8[layer].resize(
                    config.n_kv_heads * new_capacity * nb_per_pos,
                    crate::types::BlockQ8_0 { d: 0, qs: [0; 32] },
                );
                self.kv_cache_v_q8[layer].resize(
                    config.n_kv_heads * new_capacity * nb_per_pos,
                    crate::types::BlockQ8_0 { d: 0, qs: [0; 32] },
                );
            }
            self.kv_capacity = new_capacity;
        }
    }

    pub fn reset(&mut self) {
        self.seq_pos = 0;
        for layer in &mut self.kv_cache_k {
            layer.fill(half::f16::ZERO);
        }
        for layer in &mut self.kv_cache_v {
            layer.fill(half::f16::ZERO);
        }
        for layer in &mut self.kv_cache_k_q8 {
            for block in layer.iter_mut() {
                block.d = 0;
                block.qs.fill(0);
            }
        }
        for layer in &mut self.kv_cache_v_q8 {
            for block in layer.iter_mut() {
                block.d = 0;
                block.qs.fill(0);
            }
        }
        // Reset timing statistics
        if let Some(ref mut timing) = *self.timing.borrow_mut() {
            timing.ops.clear();
        }
    }

    /// Forward pass returning reference to logits buffer
    pub fn forward(&mut self, token_id: u32) -> Result<&[f32], String> {
        self.arena.reset();
        self.ensure_kv_capacity();

        let n_layers = self.model.config().n_layers;

        // 1. Embedding lookup
        let t_emb = std::time::Instant::now();
        self.embed_token(token_id)?;
        self.time_op("embed", t_emb.elapsed().as_micros() as u64);

        // 2. Process each layer
        for layer_idx in 0..n_layers {
            self.forward_layer(layer_idx)?;
        }

        // 3. Final norm
        let t_fn = std::time::Instant::now();
        self.final_norm()?;
        self.time_op("final_norm", t_fn.elapsed().as_micros() as u64);

        // 4. Output projection
        let t_out = std::time::Instant::now();
        self.output_projection()?;
        self.time_op("output_proj", t_out.elapsed().as_micros() as u64);

        self.seq_pos += 1;
        Ok(&self.logits_buf)
    }

    /// Batch forward pass for prefill (multiple tokens at once)
    /// Uses tiled GEMV for better performance when n_tokens >= 8
    pub fn forward_batch(
        &mut self,
        token_ids: &[u32],
    ) -> Result<&[f32], String> {
        let n_tokens = token_ids.len();
        if n_tokens == 0 {
            return Err("Empty token batch".to_string());
        }
        if n_tokens == 1 {
            // Fall back to single token path for efficiency
            self.forward(token_ids[0])?;
            return Ok(&self.logits_buf);
        }

        self.arena.reset();
        self.ensure_kv_capacity_batch(n_tokens);

        // Clear input repack cache for new prefill batch
        // Previous batch's repacked input is no longer valid
        #[cfg(target_arch = "aarch64")]
        self.repacked_input.borrow_mut().clear();

        let config = self.model.config();
        let hidden_size = config.hidden_size;
        let n_layers = config.n_layers;

        // 1. Batch embedding lookup
        self.embed_tokens_batch(token_ids)?;

        // 2. Process each layer with batch operations
        for layer_idx in 0..n_layers {
            self.forward_layer_batch(layer_idx, n_tokens)?;
        }

        // 3. Final norm (only on last token)
        self.final_norm_batch(n_tokens)?;

        // 4. Output projection (only on last token)
        self.output_projection_batch()?;

        // Copy last token's hidden state to hidden_buf for subsequent forward calls
        let last_token_offset = (n_tokens - 1) * hidden_size;
        self.hidden_buf[..hidden_size].copy_from_slice(
            &self.hidden_buf_batch
                [last_token_offset..last_token_offset + hidden_size],
        );

        self.seq_pos += n_tokens;
        Ok(&self.logits_buf)
    }

    /// Ensure KV cache has capacity for batch
    fn ensure_kv_capacity_batch(&mut self, n_tokens: usize) {
        let config = self.model.config();
        if self.seq_pos + n_tokens > self.kv_capacity {
            let new_capacity = (self.kv_capacity * 2)
                .max(self.seq_pos + n_tokens)
                .min(config.context_length);
            for layer in 0..config.n_layers {
                self.kv_cache_k[layer].resize(
                    config.n_kv_heads * new_capacity * config.head_dim(),
                    half::f16::ZERO,
                );
                self.kv_cache_v[layer].resize(
                    config.n_kv_heads * new_capacity * config.head_dim(),
                    half::f16::ZERO,
                );
            }
            self.kv_capacity = new_capacity;
        }
    }

    /// Batch embedding lookup: fill hidden_buf_batch with [n_tokens * hidden_size]
    fn embed_tokens_batch(&mut self, token_ids: &[u32]) -> Result<(), String> {
        let n_tokens = token_ids.len();
        let config = self.model.config();
        let hidden_size = config.hidden_size;

        // Resize batch buffer
        if self.hidden_buf_batch.len() != n_tokens * hidden_size {
            self.hidden_buf_batch.resize(n_tokens * hidden_size, 0.0);
        }

        let emb_tensor = self
            .model
            .gguf
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .ok_or("Embedding tensor not found")?;

        let emb_data =
            self.model.get_embeddings().ok_or("No embedding weights")?;

        // Process each token's embedding
        for (token_idx, &token_id) in token_ids.iter().enumerate() {
            let out_offset = token_idx * hidden_size;
            match emb_tensor.quant_type {
                QuantType::F32 => {
                    let nb1 = emb_tensor.strides[1] as usize;
                    let col_offset = (token_id as usize) * nb1;
                    for h in 0..hidden_size {
                        self.hidden_buf_batch[out_offset + h] =
                            f32::from_le_bytes(
                                emb_data[col_offset + h * 4
                                    ..col_offset + h * 4 + 4]
                                    .try_into()
                                    .unwrap(),
                            );
                    }
                }
                QuantType::F16 => {
                    let nb1 = emb_tensor.strides[1] as usize;
                    let col_offset = (token_id as usize) * nb1;
                    for h in 0..hidden_size {
                        self.hidden_buf_batch[out_offset + h] =
                            half::f16::from_le_bytes(
                                emb_data[col_offset + h * 2
                                    ..col_offset + h * 2 + 2]
                                    .try_into()
                                    .unwrap(),
                            )
                            .to_f32();
                    }
                }
                QuantType::Q6_K => {
                    let nb = hidden_size / 256;
                    let block_size = std::mem::size_of::<BlockQ6_K>();
                    let nb1 = emb_tensor.strides[1] as usize;
                    for block_idx in 0..nb {
                        let h_base = out_offset + block_idx * 256;
                        let col_offset =
                            (token_id as usize) * nb1 + block_idx * block_size;
                        let block: &BlockQ6_K = unsafe {
                            &*(emb_data.as_ptr().add(col_offset)
                                as *const BlockQ6_K)
                        };

                        let block_vals =
                            crate::backend::arm::dequant::dequantize_q6_k_block(
                                block,
                            );
                        self.hidden_buf_batch[h_base..h_base + 256]
                            .copy_from_slice(&block_vals);
                    }
                }
                QuantType::Q5_K => {
                    let nb = hidden_size / 256;
                    let block_size = std::mem::size_of::<BlockQ5_K>();
                    let nb1 = emb_tensor.strides[1] as usize;
                    for block_idx in 0..nb {
                        let h_base = out_offset + block_idx * 256;
                        let col_offset =
                            (token_id as usize) * nb1 + block_idx * block_size;
                        let block: &BlockQ5_K = unsafe {
                            &*(emb_data.as_ptr().add(col_offset)
                                as *const BlockQ5_K)
                        };
                        let block_vals =
                            crate::backend::arm::dequant::dequant_q5_k_block(
                                block,
                            );
                        self.hidden_buf_batch[h_base..h_base + 256]
                            .copy_from_slice(&block_vals);
                    }
                }
                QuantType::Q4_K => {
                    let nb = hidden_size / 256;
                    let block_size = std::mem::size_of::<BlockQ4_K>();
                    let col_offset = (token_id as usize) * nb * block_size;
                    for block_idx in 0..nb {
                        let h_base = out_offset + block_idx * 256;
                        let block: &BlockQ4_K = unsafe {
                            &*(emb_data
                                .as_ptr()
                                .add(col_offset + block_idx * block_size)
                                as *const BlockQ4_K)
                        };
                        let block_vals =
                            crate::backend::arm::dequant::dequantize_q4_k_block(
                                block,
                            );
                        self.hidden_buf_batch[h_base..h_base + 256]
                            .copy_from_slice(&block_vals);
                    }
                }
                _ => {
                    return Err(format!(
                        "Unsupported embedding type for batch: {:?}",
                        emb_tensor.quant_type
                    ));
                }
            }
        }
        Ok(())
    }

    fn embed_token(&mut self, token_id: u32) -> Result<(), String> {
        let config = self.model.config();
        let hidden_size = config.hidden_size;

        let emb_tensor = self
            .model
            .gguf
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .ok_or("Embedding tensor not found")?;

        let emb_data =
            self.model.get_embeddings().ok_or("No embedding weights")?;

        match emb_tensor.quant_type {
            QuantType::F32 => {
                let nb1 = emb_tensor.strides[1] as usize;
                let col_offset = (token_id as usize) * nb1;
                for h in 0..hidden_size {
                    self.hidden_buf[h] = f32::from_le_bytes(
                        emb_data[col_offset + h * 4..col_offset + h * 4 + 4]
                            .try_into()
                            .unwrap(),
                    );
                }
            }
            QuantType::F16 => {
                let nb1 = emb_tensor.strides[1] as usize;
                let col_offset = (token_id as usize) * nb1;
                for h in 0..hidden_size {
                    self.hidden_buf[h] = half::f16::from_le_bytes(
                        emb_data[col_offset + h * 2..col_offset + h * 2 + 2]
                            .try_into()
                            .unwrap(),
                    )
                    .to_f32();
                }
            }
            QuantType::Q6_K => {
                let nb = hidden_size / 256;
                let block_size = std::mem::size_of::<BlockQ6_K>();
                let nb1 = emb_tensor.strides[1] as usize; // stride between vocab entries
                for block_idx in 0..nb {
                    let h_base = block_idx * 256;
                    // For [hidden_size, vocab_size] layout, each vocab entry is stored at stride[1] intervals
                    let col_offset =
                        (token_id as usize) * nb1 + block_idx * block_size;
                    let block: &BlockQ6_K = unsafe {
                        &*(emb_data.as_ptr().add(col_offset)
                            as *const BlockQ6_K)
                    };
                    let block_vals =
                        crate::backend::arm::dequant::dequantize_q6_k_block(
                            block,
                        );
                    self.hidden_buf[h_base..h_base + 256]
                        .copy_from_slice(&block_vals);
                }
            }
            QuantType::Q5_K => {
                let nb = hidden_size / 256;
                let block_size = std::mem::size_of::<BlockQ5_K>();
                let nb1 = emb_tensor.strides[1] as usize; // stride between vocab entries
                for block_idx in 0..nb {
                    let h_base = block_idx * 256;
                    // For [hidden_size, vocab_size] layout, each vocab entry is stored at stride[1] intervals
                    // Each vocab entry has nb blocks, but they are interleaved with other vocab entries
                    let col_offset =
                        (token_id as usize) * nb1 + block_idx * block_size;
                    let block: &BlockQ5_K = unsafe {
                        &*(emb_data.as_ptr().add(col_offset)
                            as *const BlockQ5_K)
                    };
                    let block_vals =
                        crate::backend::arm::dequant::dequant_q5_k_block(block);
                    self.hidden_buf[h_base..h_base + 256]
                        .copy_from_slice(&block_vals);
                }
            }
            QuantType::Q4_K => {
                let nb = hidden_size / 256;
                let block_size = std::mem::size_of::<BlockQ4_K>();
                let col_offset = (token_id as usize) * nb * block_size;
                for block_idx in 0..nb {
                    let h_base = block_idx * 256;
                    let block: &BlockQ4_K = unsafe {
                        &*(emb_data
                            .as_ptr()
                            .add(col_offset + block_idx * block_size)
                            as *const BlockQ4_K)
                    };
                    let block_vals =
                        crate::backend::arm::dequant::dequantize_q4_k_block(
                            block,
                        );
                    self.hidden_buf[h_base..h_base + 256]
                        .copy_from_slice(&block_vals);
                }
            }
            _ => {
                return Err(format!(
                    "Unsupported embedding type: {:?}",
                    emb_tensor.quant_type
                ));
            }
        }
        Ok(())
    }

    fn forward_layer(&mut self, layer_idx: usize) -> Result<(), String> {
        self.arena.reset();

        let config = self.model.config().clone();
        let hidden_size = config.hidden_size;
        let n_heads = config.n_heads;
        let n_kv_heads = config.n_kv_heads;
        let head_dim = config.head_dim();

        // Clone weights to avoid borrow conflicts with timing
        let weights = self.layer_weights[layer_idx].clone();

        // Get quant type for FFN (also used by attention internally)
        let quant_type = self.get_weight_quant_type(&weights.ffn_gate);

        // Save hidden state before this layer (for debugging)
        let hidden_before =
            if self.debug_mode { Some(self.hidden_buf.clone()) } else { None };

        // Attention norm
        let normed_attn: &mut [f32] = self.arena.alloc_zeroed(hidden_size);
        let t0 = std::time::Instant::now();
        self.rms_norm(&self.hidden_buf, &weights.attn_norm, normed_attn)?;
        self.time_op("rms_norm_attn", t0.elapsed().as_micros() as u64);

        // Save normed_attn for debugging
        let normed_attn_debug =
            if self.debug_mode { Some(normed_attn.to_vec()) } else { None };

        // Copy normed_attn to owned buffer to release arena borrow
        let normed_attn_owned = normed_attn.to_vec();

        // Forward attention based on architecture
        let t_attn = std::time::Instant::now();
        let attn_out = match config.attention_type {
            AttentionType::MLA => self.forward_attention_mla(
                &normed_attn_owned,
                &weights,
                layer_idx,
            )?,
            AttentionType::Standard
            | AttentionType::GQA
            | AttentionType::MQA => {
                self.forward_attention(&normed_attn_owned, &weights, layer_idx)?
            }
        };
        self.time_op("attention", t_attn.elapsed().as_micros() as u64);

        // Save attn_out for debugging
        let attn_out_debug =
            if self.debug_mode { Some(attn_out.clone()) } else { None };

        // Residual
        for i in 0..hidden_size {
            self.hidden_buf[i] += attn_out[i];
        }

        // FFN norm
        let t_ffn_norm = std::time::Instant::now();
        let normed_ffn: &mut [f32] = self.arena.alloc_zeroed(hidden_size);

        self.rms_norm(&self.hidden_buf, &weights.ffn_norm, normed_ffn)?;
        self.time_op("rms_norm_ffn", t_ffn_norm.elapsed().as_micros() as u64);

        // Save FFN normed for debugging
        let normed_ffn_debug =
            if self.debug_mode { Some(normed_ffn.to_vec()) } else { None };

        // Quantize FFN input
        let t_ffn_quant = std::time::Instant::now();
        let ffn_normed_len = normed_ffn.len();
        let ffn_quant_format =
            quantize_input_to(normed_ffn, quant_type, &mut self.quant_buf)?;
        self.time_op("quantize_ffn", t_ffn_quant.elapsed().as_micros() as u64);

        let ffn_in_features = match ffn_quant_format {
            QuantFormat::Q8_0 | QuantFormat::Q8_0x4 => {
                ((ffn_normed_len + QK8_0 - 1) / QK8_0) * QK8_0
            }
            QuantFormat::Q8_K | QuantFormat::Q8_Kx4 => {
                ((ffn_normed_len + QK_K - 1) / QK_K) * QK_K
            }
            QuantFormat::None => ffn_normed_len,
        };

        // Gate/Up projections - batch execution with single sync
        let gate: &mut [f32] =
            self.arena.alloc_zeroed(config.intermediate_size);
        let up: &mut [f32] = self.arena.alloc_zeroed(config.intermediate_size);

        // Batch Gate/Up GEMV with single synchronization
        let t_gate_up = std::time::Instant::now();

        self.linear_quantized_batch_graph(
            ffn_quant_format,
            ffn_in_features,
            &[&weights.ffn_gate, &weights.ffn_up],
            &mut [gate, up],
        )?;

        self.time_op("gemv_gate_up", t_gate_up.elapsed().as_micros() as u64);

        // Save gate and up for debugging (before SiLU)
        let (gate_before_silu, up_debug) = if self.debug_mode {
            (Some(gate.to_vec()), Some(up.to_vec()))
        } else {
            (None, None)
        };

        // SwiGLU activation (silu(gate) * up)
        let t_swiglu = std::time::Instant::now();

        let gate_after_silu = if self.debug_mode {
            // Debug mode: save intermediate states
            silu_f32_inplace(gate);
            let saved = Some(gate.to_vec());
            for i in 0..config.intermediate_size {
                gate[i] *= up[i];
            }
            saved
        } else {
            // Fast path: fused NEON kernel (single-threaded for decode)
            swiglu_f32_inplace(gate, up);
            None
        };

        self.time_op("swiglu", t_swiglu.elapsed().as_micros() as u64);

        // Quantize gate * up for Down projection
        // gate now contains silu(gate) * up result
        let t_quant = std::time::Instant::now();
        let gate_nb = (config.intermediate_size + QK_K - 1) / QK_K;
        if self.gate_q8k.len() < gate_nb {
            self.gate_q8k.resize(gate_nb, unsafe { std::mem::zeroed() });
        }
        quant::quantize_q8_k(gate, &mut self.gate_q8k[..gate_nb]);
        self.time_op("quant_ffn", t_quant.elapsed().as_micros() as u64);

        // Save gate * up for debugging
        let gate_times_up_debug =
            if self.debug_mode { Some(gate.to_vec()) } else { None };

        // Down projection using pre-quantized input (gate * up)
        // Input was already quantized during SwiGLU phase
        let t_down = std::time::Instant::now();
        let ffn_out: &mut [f32] = self.arena.alloc_zeroed(hidden_size);

        {
            let tensor =
                self.model.get_tensor_meta(&weights.ffn_down).ok_or_else(
                    || format!("Weight '{}' not found", &weights.ffn_down),
                )?;
            let weight_data =
                self.model.get_tensor(&weights.ffn_down).ok_or_else(|| {
                    format!("Weight data '{}' not found", &weights.ffn_down)
                })?;
            let stride = tensor.strides.get(1).copied().unwrap_or(0) as usize;

            // Use pre-quantized gate_q8k (already contains gate * up)
            linear::linear_q8_k(
                &self.gate_q8k[..gate_nb],
                config.intermediate_size,
                weight_data,
                tensor.quant_type,
                stride,
                ffn_out,
                self.n_threads,
            )?;
        }
        self.time_op("gemv_down", t_down.elapsed().as_micros() as u64);

        // Save FFN output for debugging
        let ffn_out_debug =
            if self.debug_mode { Some(ffn_out.to_vec()) } else { None };

        // Residual
        for i in 0..hidden_size {
            self.hidden_buf[i] += ffn_out[i];
        }

        // Save debug state
        if self.debug_mode {
            let debug_state = LayerDebugState {
                layer_idx,
                seq_pos: self.seq_pos,
                hidden_before: hidden_before.unwrap(),
                hidden_after: self.hidden_buf.clone(),
                normed_attn: normed_attn_debug.unwrap(),
                q: vec![],           // Not available after refactoring
                k: vec![],           // Not available after refactoring
                v: vec![],           // Not available after refactoring
                q_normed: vec![],    // Not available after refactoring
                k_normed: vec![],    // Not available after refactoring
                attn_output: vec![], // Not available after refactoring
                attn_out: attn_out_debug.unwrap(),
                normed_ffn: normed_ffn_debug.unwrap(),
                gate: gate_before_silu.unwrap(),
                up: up_debug.unwrap(),
                gate_times_up: gate_times_up_debug.unwrap(),
                ffn_out: ffn_out_debug.unwrap(),
            };
            self.debug_states.push(debug_state);
        }

        Ok(())
    }

    /// Batch layer forward pass using tiled GEMV
    fn forward_layer_batch(
        &mut self,
        layer_idx: usize,
        n_tokens: usize,
    ) -> Result<(), String> {
        self.arena.reset();

        let config = self.model.config().clone();
        let hidden_size = config.hidden_size;
        let n_heads = config.n_heads;
        let n_kv_heads = config.n_kv_heads;
        let head_dim = config.head_dim();
        let intermediate_size = config.intermediate_size;

        // Clone weight names to avoid borrow conflicts with mutable self calls
        let weights = self.layer_weights[layer_idx].clone();

        // Take ownership of batch buffers to avoid borrow conflicts
        // We'll put them back at the end
        let mut batch_q = std::mem::take(&mut self.batch_q);
        let mut batch_k = std::mem::take(&mut self.batch_k);
        let mut batch_v = std::mem::take(&mut self.batch_v);
        let mut batch_q_normed = std::mem::take(&mut self.batch_q_normed);
        let mut batch_k_normed = std::mem::take(&mut self.batch_k_normed);
        let mut batch_attn_output = std::mem::take(&mut self.batch_attn_output);
        let mut batch_gate = std::mem::take(&mut self.batch_gate);
        let mut batch_up = std::mem::take(&mut self.batch_up);
        // Take transient buffers too
        let mut batch_normed_attn = std::mem::take(&mut self.batch_normed_attn);
        let mut batch_attn_out = std::mem::take(&mut self.batch_attn_out);
        let mut batch_normed_ffn = std::mem::take(&mut self.batch_normed_ffn);
        let mut batch_ffn_out = std::mem::take(&mut self.batch_ffn_out);

        // Resize buffers if needed and get slices
        let q_len = n_tokens * n_heads * head_dim;
        let k_len = n_tokens * n_kv_heads * head_dim;
        let v_len = n_tokens * n_kv_heads * head_dim;
        let gate_len = n_tokens * intermediate_size;

        if batch_q.len() < q_len {
            batch_q.resize(q_len, 0.0);
        }
        if batch_k.len() < k_len {
            batch_k.resize(k_len, 0.0);
        }
        if batch_v.len() < v_len {
            batch_v.resize(v_len, 0.0);
        }
        if batch_q_normed.len() < q_len {
            batch_q_normed.resize(q_len, 0.0);
        }
        if batch_k_normed.len() < k_len {
            batch_k_normed.resize(k_len, 0.0);
        }
        if batch_attn_output.len() < q_len {
            batch_attn_output.resize(q_len, 0.0);
        }
        if batch_gate.len() < gate_len {
            batch_gate.resize(gate_len, 0.0);
        }
        if batch_up.len() < gate_len {
            batch_up.resize(gate_len, 0.0);
        }

        // Resize transient buffers
        let batch_len = n_tokens * hidden_size;
        if batch_normed_attn.len() < batch_len {
            batch_normed_attn.resize(batch_len, 0.0);
        }
        if batch_attn_out.len() < batch_len {
            batch_attn_out.resize(batch_len, 0.0);
        }
        if batch_normed_ffn.len() < batch_len {
            batch_normed_ffn.resize(batch_len, 0.0);
        }
        if batch_ffn_out.len() < batch_len {
            batch_ffn_out.resize(batch_len, 0.0);
        }

        // Note: Buffers will be written by the operations, no need to pre-fill
        // Only fill buffers that need zero-initialization (accumulators)
        // batch_q, batch_k, batch_v, gate, up are outputs of GEMV - no fill needed
        // batch_q_normed, batch_k_normed are copy destinations - no fill needed
        // batch_attn_output is output of flash_attn - no fill needed
        // normed_attn, attn_out, normed_ffn, ffn_out are intermediate - no fill needed

        // Get slices (now we own the Vecs, so no borrow conflict)
        let q = &mut batch_q[..q_len];
        let k = &mut batch_k[..k_len];
        let v = &mut batch_v[..v_len];
        let q_normed = &mut batch_q_normed[..q_len];
        let k_normed = &mut batch_k_normed[..k_len];
        let attn_output = &mut batch_attn_output[..q_len];
        let gate = &mut batch_gate[..gate_len];
        let up = &mut batch_up[..gate_len];
        let normed_attn = &mut batch_normed_attn[..batch_len];
        let attn_out = &mut batch_attn_out[..batch_len];
        let normed_ffn = &mut batch_normed_ffn[..batch_len];
        let ffn_out = &mut batch_ffn_out[..batch_len];

        // Batch attention norm
        let t_norm = std::time::Instant::now();
        self.rms_norm_batch(
            &self.hidden_buf_batch,
            &weights.attn_norm,
            normed_attn,
            n_tokens,
        )?;
        self.time_op("attn_norm", t_norm.elapsed().as_micros() as u64);

        // Quantize batch input
        let quant_type = self.get_weight_quant_type(&weights.attn_q);
        let t_quant = std::time::Instant::now();
        quantize_input_batch(
            normed_attn,
            hidden_size,
            n_tokens,
            quant_type,
            &mut self.quant_buf_batch,
        )?;
        self.time_op("quant", t_quant.elapsed().as_micros() as u64);
        let quant_format = self.quant_buf_batch.active;
        let in_features = hidden_size;

        // Batch QKV projections - single synchronization using graph execution
        // CRITICAL: All GEMMs share one thread pool sync
        let t_qkv = std::time::Instant::now();

        self.linear_gemm_batch_graph(
            quant_format,
            in_features,
            n_tokens,
            &[&weights.attn_q, &weights.attn_k, &weights.attn_v],
            &mut [q, k, v],
        )?;
        self.time_op("qkv_proj", t_qkv.elapsed().as_micros() as u64);

        // Add Q/K/V bias if present (batch version)
        self.add_bias_batch(q, &weights.attn_q_bias, n_tokens)?;
        self.add_bias_batch(k, &weights.attn_k_bias, n_tokens)?;
        self.add_bias_batch(v, &weights.attn_v_bias, n_tokens)?;

        // Batch Q/K norm - DISABLED to match single token path
        // Note: Qwen3 uses Q/K norm, but we disable it for now to test if it's causing issues
        let has_qk_norm = self.model.get_tensor(&weights.attn_q_norm).is_some()
            && self.model.get_tensor(&weights.attn_k_norm).is_some();

        if has_qk_norm {
            let t_qk_norm = std::time::Instant::now();
            self.qk_norm_batch(
                q,
                &weights.attn_q_norm,
                n_heads,
                head_dim,
                n_tokens,
                q_normed,
            )?;
            self.qk_norm_batch(
                k,
                &weights.attn_k_norm,
                n_kv_heads,
                head_dim,
                n_tokens,
                k_normed,
            )?;
            self.time_op("qk_norm", t_qk_norm.elapsed().as_micros() as u64);
        } else {
            // Copy q and k to q_normed and k_normed without norm
            q_normed[..q.len()].copy_from_slice(q);
            k_normed[..k.len()].copy_from_slice(k);
        }

        // Batch RoPE with position offsets - parallel execution
        let t_rope = std::time::Instant::now();

        // Parallel RoPE using work stealing
        let seq_pos = self.seq_pos;
        let rope_freq_base = config.rope_freq_base;

        #[repr(C)]
        struct RopeWork {
            q_normed: usize,
            k_normed: usize,
            n_heads: usize,
            n_kv_heads: usize,
            head_dim: usize,
            seq_pos: usize,
            rope_freq_base: f32,
        }

        let work = RopeWork {
            q_normed: q_normed.as_mut_ptr() as usize,
            k_normed: k_normed.as_mut_ptr() as usize,
            n_heads,
            n_kv_heads,
            head_dim,
            seq_pos,
            rope_freq_base,
        };

        unsafe fn rope_work_fn(token_idx: usize, _tid: usize, data: *const u8) {
            let work = &*(data as *const RopeWork);
            let q_normed = work.q_normed as *mut f32;
            let k_normed = work.k_normed as *mut f32;
            let pos = work.seq_pos + token_idx;

            // RoPE for Q
            let q_start = token_idx * work.n_heads * work.head_dim;
            let q_slice = std::slice::from_raw_parts_mut(
                q_normed.add(q_start),
                work.n_heads * work.head_dim,
            );
            rope_f32_inplace(
                q_slice,
                pos,
                work.head_dim,
                work.head_dim,
                work.rope_freq_base,
            );

            // RoPE for K
            let k_start = token_idx * work.n_kv_heads * work.head_dim;
            let k_slice = std::slice::from_raw_parts_mut(
                k_normed.add(k_start),
                work.n_kv_heads * work.head_dim,
            );
            rope_f32_inplace(
                k_slice,
                pos,
                work.head_dim,
                work.head_dim,
                work.rope_freq_base,
            );
        }

        unsafe {
            crate::backend::thread_pool::parallel_stealing_raw(
                n_tokens,
                self.n_threads_batch,
                rope_work_fn,
                &work as *const _ as *const u8,
            );
        }

        self.time_op("rope", t_rope.elapsed().as_micros() as u64);

        // Batch KV cache update
        let t_kv = std::time::Instant::now();
        for token_idx in 0..n_tokens {
            let kv_pos = self.seq_pos + token_idx;
            let kv_offset = kv_pos * head_dim;
            for h in 0..n_kv_heads {
                let src_offset =
                    token_idx * n_kv_heads * head_dim + h * head_dim;
                let dst_offset = h * self.kv_capacity * head_dim + kv_offset;

                // Convert F32 to F16 for KV cache storage
                for (i, &val) in k_normed[src_offset..src_offset + head_dim]
                    .iter()
                    .enumerate()
                {
                    self.kv_cache_k[layer_idx][dst_offset + i] =
                        half::f16::from_f32(val);
                }
                for (i, &val) in v[token_idx * n_kv_heads * head_dim
                    + h * head_dim
                    ..token_idx * n_kv_heads * head_dim + (h + 1) * head_dim]
                    .iter()
                    .enumerate()
                {
                    self.kv_cache_v[layer_idx][dst_offset + i] =
                        half::f16::from_f32(val);
                }
            }
        }
        self.time_op("kv_cache", t_kv.elapsed().as_micros() as u64);

        // Batch attention using tiled flash attention (optimized for prefill)
        // Use F16 KV cache directly with fused F32·F16 vec_dot
        let t_attn = std::time::Instant::now();

        flash_attn_multihead_causal_tiled_f16(
            q_normed,
            &self.kv_cache_k[layer_idx],
            &self.kv_cache_v[layer_idx],
            attn_output,
            n_tokens,
            n_heads,
            n_kv_heads,
            head_dim,
            self.seq_pos, // KV offset
            1.0 / (head_dim as f32).sqrt(),
        );
        self.time_op("attention", t_attn.elapsed().as_micros() as u64);

        // Batch output projection - use optimized graph path
        // Quantize attention output first
        let o_proj_quant_type =
            self.get_weight_quant_type(&weights.attn_output);
        let t_o_quant = std::time::Instant::now();
        quantize_input_batch(
            attn_output,
            hidden_size,
            n_tokens,
            o_proj_quant_type,
            &mut self.quant_buf_batch,
        )?;
        self.time_op("o_proj_quant", t_o_quant.elapsed().as_micros() as u64);
        let o_proj_quant_format = self.quant_buf_batch.active;

        let t_o = std::time::Instant::now();
        self.linear_gemm_batch_graph(
            o_proj_quant_format,
            hidden_size,
            n_tokens,
            &[&weights.attn_output],
            &mut [attn_out],
        )?;
        self.time_op("o_proj", t_o.elapsed().as_micros() as u64);

        // Batch residual
        for i in 0..n_tokens * hidden_size {
            self.hidden_buf_batch[i] += attn_out[i];
        }

        // Batch FFN norm
        let t_ffn_norm = std::time::Instant::now();
        self.rms_norm_batch(
            &self.hidden_buf_batch,
            &weights.ffn_norm,
            normed_ffn,
            n_tokens,
        )?;
        self.time_op("ffn_norm", t_ffn_norm.elapsed().as_micros() as u64);

        // Check if fused interleaved GEMM is applicable for gate/up projections
        // Requirements: n_tokens % 4 == 0, out_features % 8 == 0
        #[cfg(target_arch = "aarch64")]
        let can_use_fused_interleaved = {
            let gate_quant_type = self.get_weight_quant_type(&weights.ffn_gate);
            let up_quant_type = self.get_weight_quant_type(&weights.ffn_up);
            let gate_intermediate_size = gate.len() / n_tokens;
            let up_intermediate_size = up.len() / n_tokens;

            n_tokens % 4 == 0
                && gate_intermediate_size % 8 == 0
                && up_intermediate_size % 8 == 0
                && matches!(
                    gate_quant_type,
                    QuantType::Q4_K | QuantType::Q5_K | QuantType::Q6_K
                )
                && matches!(
                    up_quant_type,
                    QuantType::Q4_K | QuantType::Q5_K | QuantType::Q6_K
                )
        };

        #[cfg(not(target_arch = "aarch64"))]
        let can_use_fused_interleaved = false;

        // Check if down_proj can use interleaved GEMM
        #[cfg(target_arch = "aarch64")]
        let can_use_interleaved_down = {
            let down_quant_type = self.get_weight_quant_type(&weights.ffn_down);
            n_tokens % 4 == 0
                && hidden_size % 8 == 0
                && matches!(
                    down_quant_type,
                    QuantType::Q4_K | QuantType::Q5_K | QuantType::Q6_K
                )
        };

        #[cfg(not(target_arch = "aarch64"))]
        let can_use_interleaved_down = false;

        // Batch Gate/Up projections
        let t_gate_up = std::time::Instant::now();

        #[cfg(target_arch = "aarch64")]
        if can_use_fused_interleaved {
            // Fused path: F32 -> Q8_Kx4 -> GEMM (single pass, no pre-quantization)
            self.linear_gemm_batch_interleaved_fused(
                normed_ffn,
                hidden_size,
                n_tokens,
                &[&weights.ffn_gate, &weights.ffn_up],
                &mut [gate, up],
            )?;
        } else {
            // Fallback: quantize first, then GEMM
            quantize_input_batch(
                normed_ffn,
                hidden_size,
                n_tokens,
                quant_type,
                &mut self.quant_buf_batch,
            )?;
            let ffn_quant_format = self.quant_buf_batch.active;
            self.linear_gemm_batch_graph(
                ffn_quant_format,
                hidden_size,
                n_tokens,
                &[&weights.ffn_gate, &weights.ffn_up],
                &mut [gate, up],
            )?;
        }

        #[cfg(not(target_arch = "aarch64"))]
        {
            quantize_input_batch(
                normed_ffn,
                hidden_size,
                n_tokens,
                quant_type,
                &mut self.quant_buf_batch,
            )?;
            let ffn_quant_format = self.quant_buf_batch.active;
            self.linear_gemm_batch_graph(
                ffn_quant_format,
                hidden_size,
                n_tokens,
                &[&weights.ffn_gate, &weights.ffn_up],
                &mut [gate, up],
            )?;
        }
        self.time_op("gate_up_proj", t_gate_up.elapsed().as_micros() as u64);

        // Batch SwiGLU - fused NEON kernel with row-based parallelism
        let t_swiglu = std::time::Instant::now();
        swiglu_f32_inplace_parallel_rows(gate, up, n_tokens, intermediate_size);
        self.time_op("swiglu", t_swiglu.elapsed().as_micros() as u64);

        // Batch Down projection
        let t_down = std::time::Instant::now();
        #[cfg(target_arch = "aarch64")]
        if can_use_interleaved_down {
            // Fused interleaved path: F32 -> Q8_Kx4 -> GEMM
            self.linear_gemm_batch_interleaved_fused(
                gate,
                intermediate_size,
                n_tokens,
                &[&weights.ffn_down],
                &mut [ffn_out],
            )?;
        } else {
            // Fallback: quantize first, then GEMM
            let down_proj_quant_type =
                self.get_weight_quant_type(&weights.ffn_down);
            quantize_input_batch(
                gate,
                intermediate_size,
                n_tokens,
                down_proj_quant_type,
                &mut self.quant_buf_batch,
            )?;
            let down_proj_quant_format = self.quant_buf_batch.active;
            self.linear_gemm_batch_graph(
                down_proj_quant_format,
                intermediate_size,
                n_tokens,
                &[&weights.ffn_down],
                &mut [ffn_out],
            )?;
        }

        #[cfg(not(target_arch = "aarch64"))]
        {
            let down_proj_quant_type =
                self.get_weight_quant_type(&weights.ffn_down);
            quantize_input_batch(
                gate,
                intermediate_size,
                n_tokens,
                down_proj_quant_type,
                &mut self.quant_buf_batch,
            )?;
            let down_proj_quant_format = self.quant_buf_batch.active;
            self.linear_gemm_batch_graph(
                down_proj_quant_format,
                intermediate_size,
                n_tokens,
                &[&weights.ffn_down],
                &mut [ffn_out],
            )?;
        }
        self.time_op("down_proj", t_down.elapsed().as_micros() as u64);

        // Batch residual
        for i in 0..n_tokens * hidden_size {
            self.hidden_buf_batch[i] += ffn_out[i];
        }

        // Put back batch buffers
        self.batch_q = batch_q;
        self.batch_k = batch_k;
        self.batch_v = batch_v;
        self.batch_q_normed = batch_q_normed;
        self.batch_k_normed = batch_k_normed;
        self.batch_attn_output = batch_attn_output;
        self.batch_gate = batch_gate;
        self.batch_up = batch_up;
        self.batch_normed_attn = batch_normed_attn;
        self.batch_attn_out = batch_attn_out;
        self.batch_normed_ffn = batch_normed_ffn;
        self.batch_ffn_out = batch_ffn_out;

        Ok(())
    }

    /// Forward pass for standard attention (single token decode)
    ///
    /// Handles: Q/K/V projection, Q/K norm, RoPE, KV cache update,
    /// flash attention, output projection
    ///
    /// Returns attention output [hidden_size] (before residual add)
    fn forward_attention(
        &mut self,
        normed_attn: &[f32],
        weights: &LayerWeightNames,
        layer_idx: usize,
    ) -> Result<Vec<f32>, String> {
        let config = self.model.config().clone();
        let n_heads = config.n_heads;
        let n_kv_heads = config.n_kv_heads;
        let head_dim = config.head_dim();
        let hidden_size = config.hidden_size;

        // Quantize input for projections
        let quant_type = self.get_weight_quant_type(&weights.attn_q);
        let normed_len = normed_attn.len();
        let quant_format =
            quantize_input_to(normed_attn, quant_type, &mut self.quant_buf)?;

        let in_features = match quant_format {
            QuantFormat::Q8_0 | QuantFormat::Q8_0x4 => {
                ((normed_len + QK8_0 - 1) / QK8_0) * QK8_0
            }
            QuantFormat::Q8_K | QuantFormat::Q8_Kx4 => {
                ((normed_len + QK_K - 1) / QK_K) * QK_K
            }
            QuantFormat::None => normed_len,
        };

        // Use pre-allocated decode buffers via raw pointers to avoid borrow conflicts
        let q_size = n_heads * head_dim;
        let kv_size = n_kv_heads * head_dim;

        // Get raw pointers to buffers
        let q_ptr = self.decode_q.as_mut_ptr();
        let k_ptr = self.decode_k.as_mut_ptr();
        let v_ptr = self.decode_v.as_mut_ptr();

        // Zero buffers
        unsafe {
            std::ptr::write_bytes(q_ptr, 0, q_size);
            std::ptr::write_bytes(k_ptr, 0, kv_size);
            std::ptr::write_bytes(v_ptr, 0, kv_size);
        }

        // Batch Q/K/V GEMV
        unsafe {
            let q = std::slice::from_raw_parts_mut(q_ptr, q_size);
            let k = std::slice::from_raw_parts_mut(k_ptr, kv_size);
            let v = std::slice::from_raw_parts_mut(v_ptr, kv_size);

            self.linear_quantized_batch_graph(
                quant_format,
                in_features,
                &[&weights.attn_q, &weights.attn_k, &weights.attn_v],
                &mut [q, k, v],
            )?;

            // Add Q/K/V bias if present
            self.add_bias(q, &weights.attn_q_bias)?;
            self.add_bias(k, &weights.attn_k_bias)?;
            self.add_bias(v, &weights.attn_v_bias)?;

            // Q/K norm (optional)
            let has_qk_norm =
                self.model.get_tensor(&weights.attn_q_norm).is_some()
                    && self.model.get_tensor(&weights.attn_k_norm).is_some();

            if has_qk_norm {
                self.decode_q_tmp[..q_size].copy_from_slice(&q[..q_size]);
                self.qk_norm(
                    &self.decode_q_tmp[..q_size],
                    &weights.attn_q_norm,
                    n_heads,
                    head_dim,
                    q,
                )?;

                self.decode_k_tmp[..kv_size].copy_from_slice(&k[..kv_size]);
                self.qk_norm(
                    &self.decode_k_tmp[..kv_size],
                    &weights.attn_k_norm,
                    n_kv_heads,
                    head_dim,
                    k,
                )?;
            }

            // RoPE
            rope_f32_inplace(
                q,
                self.seq_pos,
                head_dim,
                head_dim,
                config.rope_freq_base,
            );
            rope_f32_inplace(
                k,
                self.seq_pos,
                head_dim,
                head_dim,
                config.rope_freq_base,
            );

            // KV cache update
            let kv_head_offset = self.seq_pos * head_dim;
            let nb_per_pos = (head_dim + QK8_0 - 1) / QK8_0;

            for h in 0..n_kv_heads {
                let src_offset = h * head_dim;
                let dst_offset =
                    h * self.kv_capacity * head_dim + kv_head_offset;

                if self.kv_cache_type == KvCacheType::F16 {
                    // Convert F32 to F16 for KV cache storage
                    for (i, &val) in
                        k[src_offset..src_offset + head_dim].iter().enumerate()
                    {
                        self.kv_cache_k[layer_idx][dst_offset + i] =
                            half::f16::from_f32(val);
                    }
                    for (i, &val) in
                        v[src_offset..src_offset + head_dim].iter().enumerate()
                    {
                        self.kv_cache_v[layer_idx][dst_offset + i] =
                            half::f16::from_f32(val);
                    }
                }

                if self.kv_cache_type == KvCacheType::Q8_0 {
                    let q8_offset = h * self.kv_capacity * nb_per_pos
                        + self.seq_pos * nb_per_pos;

                    crate::backend::arm::quant::quantize_q8_0(
                        &k[src_offset..src_offset + head_dim],
                        &mut self.kv_cache_k_q8[layer_idx]
                            [q8_offset..q8_offset + nb_per_pos],
                    );

                    crate::backend::arm::quant::quantize_q8_0(
                        &v[src_offset..src_offset + head_dim],
                        &mut self.kv_cache_v_q8[layer_idx]
                            [q8_offset..q8_offset + nb_per_pos],
                    );
                }
            }

            // Flash attention - sequential for decode (single token)
            // Parallelizing across heads for single-token decode has too much overhead
            // The thread spawn cost exceeds the compute benefit for memory-bound flash attention
            let attn_output_size = n_heads * head_dim;
            let attn_output_ptr = self.decode_attn_output.as_mut_ptr();
            std::ptr::write_bytes(attn_output_ptr, 0, attn_output_size);
            let attn_output = std::slice::from_raw_parts_mut(
                attn_output_ptr,
                attn_output_size,
            );

            let scale = 1.0 / (head_dim as f32).sqrt();

            if self.kv_cache_type == KvCacheType::Q8_0 {
                for h in 0..n_heads {
                    let kv_head_idx = h * n_kv_heads / n_heads;
                    let q8_offset = kv_head_idx * self.kv_capacity * nb_per_pos;

                    flash_attn_q8_0_optimized(
                        &q[h * head_dim..(h + 1) * head_dim],
                        &self.kv_cache_k_q8[layer_idx][q8_offset
                            ..q8_offset + (self.seq_pos + 1) * nb_per_pos],
                        &self.kv_cache_v_q8[layer_idx][q8_offset
                            ..q8_offset + (self.seq_pos + 1) * nb_per_pos],
                        self.seq_pos + 1,
                        head_dim,
                        &mut attn_output[h * head_dim..(h + 1) * head_dim],
                        scale,
                    );
                }
            } else {
                // F16 KV cache - use fused F16 flash attention (no conversion needed)
                for h in 0..n_heads {
                    let kv_head_idx = h * n_kv_heads / n_heads;
                    let cache_offset =
                        kv_head_idx * self.kv_capacity * head_dim;

                    flash_attn_f16(
                        &q[h * head_dim..(h + 1) * head_dim],
                        &self.kv_cache_k[layer_idx][cache_offset
                            ..cache_offset + (self.seq_pos + 1) * head_dim],
                        &self.kv_cache_v[layer_idx][cache_offset
                            ..cache_offset + (self.seq_pos + 1) * head_dim],
                        None,
                        &mut attn_output[h * head_dim..(h + 1) * head_dim],
                        head_dim,
                        self.seq_pos + 1,
                        scale,
                    );
                }
            }

            // Output projection
            let attn_out_ptr = self.decode_attn_out.as_mut_ptr();
            std::ptr::write_bytes(attn_out_ptr, 0, hidden_size);
            let attn_out =
                std::slice::from_raw_parts_mut(attn_out_ptr, hidden_size);

            let tensor =
                self.model.get_tensor_meta(&weights.attn_output).ok_or_else(
                    || format!("Weight '{}' not found", &weights.attn_output),
                )?;
            let weight_data = self
                .model
                .get_tensor(&weights.attn_output)
                .ok_or_else(|| {
                    format!("Weight data '{}' not found", &weights.attn_output)
                })?;
            let stride = tensor.strides.get(1).copied().unwrap_or(0) as usize;

            linear::linear_f32_with_buf(
                &attn_output,
                weight_data,
                tensor.quant_type,
                stride,
                attn_out,
                self.n_threads,
                &mut self.attn_output_q8k,
            )?;

            Ok(attn_out.to_vec())
        }
    }

    /// Forward pass for MLA attention (single token decode)
    ///
    /// MLA computation flow:
    /// 1. Q = hidden @ wq
    /// 2. KV_A = hidden @ attn_kv_a_mqa → [kv_lora_rank + qk_rope_head_dim]
    /// 3. KV_A_normed = RMSNorm(KV_A[:kv_lora_rank])
    /// 4. K = decompress from KV_A_normed @ attn_kv_b + KV_A[kv_lora_rank:]
    /// 5. V = decompress from KV_A_normed @ attn_kv_b
    /// 6. Apply RoPE to Q and K's RoPE part
    /// 7. Flash attention
    /// 8. Output projection
    #[allow(clippy::too_many_arguments)]
    fn forward_attention_mla(
        &mut self,
        normed_attn: &[f32],
        weights: &LayerWeightNames,
        layer_idx: usize,
    ) -> Result<Vec<f32>, String> {
        let config = self.model.config().clone();
        let hidden_size = config.hidden_size;
        let n_heads = config.n_heads;
        let n_kv_heads = config.n_kv_heads;

        // MLA-specific dimensions (read from GGUF metadata in production)
        // For DeepSeek-V2-Lite:
        let kv_lora_rank = 512usize;
        let qk_rope_head_dim = 64usize;
        let qk_nope_head_dim = 128usize;
        let v_head_dim = 128usize;
        let head_dim = qk_nope_head_dim + qk_rope_head_dim; // 192 for MLA

        // Step 1: Project Q
        let quant_type = self.get_weight_quant_type(&weights.attn_q);
        let quant_format =
            quantize_input_to(normed_attn, quant_type, &mut self.quant_buf)?;

        let in_features = match quant_format {
            QuantFormat::Q8_0 | QuantFormat::Q8_0x4 => {
                ((hidden_size + QK8_0 - 1) / QK8_0) * QK8_0
            }
            QuantFormat::Q8_K | QuantFormat::Q8_Kx4 => {
                ((hidden_size + QK_K - 1) / QK_K) * QK_K
            }
            QuantFormat::None => hidden_size,
        };

        let mut q = vec![0.0f32; n_heads * head_dim];
        self.linear_quantized_batch_graph(
            quant_format,
            in_features,
            &[&weights.attn_q],
            &mut [&mut q],
        )?;
        self.add_bias(&mut q, &weights.attn_q_bias)?;

        // Step 2: Project KV_A (compressed latent + RoPE part of K)
        // attn_kv_a_mqa output: [kv_lora_rank + qk_rope_head_dim]
        let kv_a_output_dim = kv_lora_rank + qk_rope_head_dim;

        // Get KV_A weight and compute projection
        let kv_a_weight = weights.attn_kv_a_mqa.as_str();
        let kv_a_tensor =
            self.model.get_tensor_meta(kv_a_weight).ok_or_else(|| {
                format!("MLA KV_A weight '{}' not found", kv_a_weight)
            })?;
        let kv_a_data =
            self.model.get_tensor(kv_a_weight).ok_or_else(|| {
                format!("MLA KV_A data '{}' not found", kv_a_weight)
            })?;

        let mut kv_a = vec![0.0f32; kv_a_output_dim];
        linear::linear_f32(
            normed_attn,
            kv_a_data,
            kv_a_tensor.quant_type,
            kv_a_tensor.strides.get(1).copied().unwrap_or(0) as usize,
            &mut kv_a,
            self.n_threads,
        )?;

        // Split KV_A into compressed part and RoPE part
        let kv_compressed = &kv_a[..kv_lora_rank];
        let k_rope = &kv_a[kv_lora_rank..];

        // Step 3: Apply RMSNorm to compressed KV
        let kv_a_norm_weight =
            format!("blk.{}.attn_kv_a_norm.weight", layer_idx);
        let mut kv_compressed_normed = vec![0.0f32; kv_lora_rank];
        self.rms_norm_direct(
            kv_compressed,
            &kv_a_norm_weight,
            &mut kv_compressed_normed,
        )?;

        // Step 4: Project to get K_nope and V via attn_kv_b
        // For simplicity, assume combined attn_kv_b weight
        // Output: [n_kv_heads * (qk_nope_head_dim + v_head_dim)]
        let kv_b_output_dim = n_kv_heads * (qk_nope_head_dim + v_head_dim);

        let kv_b_weight = weights.attn_kv_b.as_str();
        let kv_b_tensor =
            self.model.get_tensor_meta(kv_b_weight).ok_or_else(|| {
                format!("MLA KV_B weight '{}' not found", kv_b_weight)
            })?;
        let kv_b_data =
            self.model.get_tensor(kv_b_weight).ok_or_else(|| {
                format!("MLA KV_B data '{}' not found", kv_b_weight)
            })?;

        let mut kv_b = vec![0.0f32; kv_b_output_dim];
        linear::linear_f32(
            &kv_compressed_normed,
            kv_b_data,
            kv_b_tensor.quant_type,
            kv_b_tensor.strides.get(1).copied().unwrap_or(0) as usize,
            &mut kv_b,
            self.n_threads,
        )?;

        // Step 5: Construct K and V
        // K = concat(K_nope, K_rope) per head
        // K_nope = kv_b[:n_kv_heads * qk_nope_head_dim]
        // V = kv_b[n_kv_heads * qk_nope_head_dim:]
        let mut k = vec![0.0f32; n_kv_heads * head_dim];
        let mut v = vec![0.0f32; n_kv_heads * v_head_dim];

        for h in 0..n_kv_heads {
            // K_nope part
            let k_nope_src =
                &kv_b[h * qk_nope_head_dim..(h + 1) * qk_nope_head_dim];
            let k_rope_src =
                &k_rope[h * qk_rope_head_dim..(h + 1) * qk_rope_head_dim];

            // K = concat(K_nope, K_rope)
            let k_dst = &mut k[h * head_dim..(h + 1) * head_dim];
            k_dst[..qk_nope_head_dim].copy_from_slice(k_nope_src);
            k_dst[qk_nope_head_dim..].copy_from_slice(k_rope_src);

            // V
            let v_offset = n_kv_heads * qk_nope_head_dim + h * v_head_dim;
            let v_src = &kv_b[v_offset..v_offset + v_head_dim];
            v[h * v_head_dim..(h + 1) * v_head_dim].copy_from_slice(v_src);
        }

        // Step 6: Apply RoPE to Q and K
        // Q's RoPE part is the last qk_rope_head_dim dimensions per head
        for h in 0..n_heads {
            let q_head = &mut q[h * head_dim..(h + 1) * head_dim];
            // Apply RoPE to Q's RoPE part (last qk_rope_head_dim dims)
            rope_f32_inplace(
                &mut q_head[qk_nope_head_dim..],
                self.seq_pos,
                qk_rope_head_dim,
                qk_rope_head_dim,
                config.rope_freq_base,
            );
        }

        for h in 0..n_kv_heads {
            let k_head = &mut k[h * head_dim..(h + 1) * head_dim];
            // Apply RoPE to K's RoPE part (last qk_rope_head_dim dims)
            rope_f32_inplace(
                &mut k_head[qk_nope_head_dim..],
                self.seq_pos,
                qk_rope_head_dim,
                qk_rope_head_dim,
                config.rope_freq_base,
            );
        }

        // Step 7: Update KV cache
        // Note: For MLA, ideally we'd store the compressed latent, but for now
        // we store the decompressed K and V to use existing cache structure
        let kv_head_offset = self.seq_pos * head_dim;
        let v_head_offset = self.seq_pos * v_head_dim;

        for h in 0..n_kv_heads {
            let k_src_offset = h * head_dim;
            let k_dst_offset = h * self.kv_capacity * head_dim + kv_head_offset;

            let v_src_offset = h * v_head_dim;
            let v_dst_offset =
                h * self.kv_capacity * v_head_dim + v_head_offset;

            // Convert F32 to F16 for KV cache storage
            for (i, &val) in
                k[k_src_offset..k_src_offset + head_dim].iter().enumerate()
            {
                self.kv_cache_k[layer_idx][k_dst_offset + i] =
                    half::f16::from_f32(val);
            }
            for (i, &val) in
                v[v_src_offset..v_src_offset + v_head_dim].iter().enumerate()
            {
                self.kv_cache_v[layer_idx][v_dst_offset + i] =
                    half::f16::from_f32(val);
            }
        }

        // Step 8: Flash attention
        // Note: For MLA, v_head_dim may differ from head_dim
        let mut attn_output = vec![0.0f32; n_heads * v_head_dim];

        for h in 0..n_heads {
            let kv_head_idx = h * n_kv_heads / n_heads;
            let k_cache_offset = kv_head_idx * self.kv_capacity * head_dim;
            let v_cache_offset = kv_head_idx * self.kv_capacity * v_head_dim;

            // Use F16 KV cache directly with fused F32·F16 vec_dot
            let k_head = &self.kv_cache_k[layer_idx][k_cache_offset
                ..k_cache_offset + (self.seq_pos + 1) * head_dim];
            let v_head = &self.kv_cache_v[layer_idx][v_cache_offset
                ..v_cache_offset + (self.seq_pos + 1) * v_head_dim];

            flash_attn_f16(
                &q[h * head_dim..(h + 1) * head_dim],
                k_head,
                v_head,
                None,
                &mut attn_output[h * v_head_dim..(h + 1) * v_head_dim],
                head_dim,
                self.seq_pos + 1,
                1.0 / (head_dim as f32).sqrt(),
            );
        }

        // Step 9: Output projection
        // Output dimension is n_heads * v_head_dim, not hidden_size
        // But attn_output.weight expects hidden_size input
        // Need to handle this dimension mismatch
        let mut attn_out = vec![0.0f32; hidden_size];

        let tensor =
            self.model.get_tensor_meta(&weights.attn_output).ok_or_else(
                || format!("Weight '{}' not found", &weights.attn_output),
            )?;
        let weight_data =
            self.model.get_tensor(&weights.attn_output).ok_or_else(|| {
                format!("Weight data '{}' not found", &weights.attn_output)
            })?;
        let stride = tensor.strides.get(1).copied().unwrap_or(0) as usize;

        // For MLA, output projection input is n_heads * v_head_dim
        // Need to check if this matches tensor dimensions
        let expected_in_features =
            tensor.dims.first().copied().unwrap_or(0) as usize;
        if expected_in_features != n_heads * v_head_dim {
            // Pad or truncate if necessary
            let padded_input: Vec<f32> = {
                let mut p = vec![0.0f32; expected_in_features];
                let copy_len = (n_heads * v_head_dim).min(expected_in_features);
                p[..copy_len].copy_from_slice(&attn_output[..copy_len]);
                p
            };
            linear::linear_f32_with_buf(
                &padded_input,
                weight_data,
                tensor.quant_type,
                stride,
                &mut attn_out,
                self.n_threads,
                &mut self.attn_output_q8k,
            )?;
        } else {
            linear::linear_f32_with_buf(
                &attn_output,
                weight_data,
                tensor.quant_type,
                stride,
                &mut attn_out,
                self.n_threads,
                &mut self.attn_output_q8k,
            )?;
        }

        Ok(attn_out)
    }

    /// Direct RMS norm without going through weight name lookup
    fn rms_norm_direct(
        &self,
        input: &[f32],
        weight_name: &str,
        output: &mut [f32],
    ) -> Result<(), String> {
        let eps = self.model.config().rms_norm_eps;
        let weight_data = self
            .model
            .get_tensor(weight_name)
            .ok_or_else(|| format!("Weight '{}' not found", weight_name))?;

        let weight_type = self
            .model
            .get_tensor_meta(weight_name)
            .map(|t| t.quant_type)
            .unwrap_or(QuantType::F32);

        rms_norm::rms_norm(input, weight_data, weight_type, output, eps)
    }

    fn rms_norm(
        &self,
        input: &[f32],
        weight_name: &str,
        output: &mut [f32],
    ) -> Result<(), String> {
        let eps = self.model.config().rms_norm_eps;
        let tensor = self.model.get_tensor_meta(weight_name);
        let weight_data = self.model.get_tensor(weight_name);

        let weight_type =
            tensor.map(|t| t.quant_type).unwrap_or(QuantType::F32);
        let weight_bytes = weight_data
            .as_deref()
            .ok_or(format!("Weight '{}' not found", weight_name))?;

        rms_norm::rms_norm(input, weight_bytes, weight_type, output, eps)
    }

    /// Batch RMS norm: [n_tokens * hidden_size] -> [n_tokens * hidden_size]
    fn rms_norm_batch(
        &self,
        input: &[f32],
        weight_name: &str,
        output: &mut [f32],
        n_tokens: usize,
    ) -> Result<(), String> {
        let eps = self.model.config().rms_norm_eps;
        let tensor = self.model.get_tensor_meta(weight_name);
        let weight_data = self.model.get_tensor(weight_name);

        let weight_type =
            tensor.map(|t| t.quant_type).unwrap_or(QuantType::F32);
        let weight_bytes = weight_data
            .as_deref()
            .ok_or(format!("Weight '{}' not found", weight_name))?;

        rms_norm::rms_norm_batch(
            input,
            weight_bytes,
            weight_type,
            output,
            n_tokens,
            eps,
        )
    }

    pub(crate) fn qk_norm(
        &self,
        input: &[f32],
        weight_name: &str,
        n_heads: usize,
        head_dim: usize,
        output: &mut [f32],
    ) -> Result<(), String> {
        let eps = self.model.config().rms_norm_eps;
        let tensor = self.model.get_tensor_meta(weight_name);
        let weight_data = self.model.get_tensor(weight_name);

        let weight_type =
            tensor.map(|t| t.quant_type).unwrap_or(QuantType::F32);
        let weight_bytes = weight_data
            .as_deref()
            .ok_or(format!("Weight '{}' not found", weight_name))?;

        rms_norm::qk_norm(
            input,
            weight_bytes,
            weight_type,
            n_heads,
            head_dim,
            output,
            eps,
        )
    }

    /// Batch QK norm: [n_tokens * n_heads * head_dim] -> [n_tokens * n_heads * head_dim]
    fn qk_norm_batch(
        &self,
        input: &[f32],
        weight_name: &str,
        n_heads: usize,
        head_dim: usize,
        n_tokens: usize,
        output: &mut [f32],
    ) -> Result<(), String> {
        let eps = self.model.config().rms_norm_eps;
        let tensor = self.model.get_tensor_meta(weight_name);
        let weight_data = self.model.get_tensor(weight_name);

        let weight_type =
            tensor.map(|t| t.quant_type).unwrap_or(QuantType::F32);
        let weight_bytes = weight_data
            .as_deref()
            .ok_or(format!("Weight '{}' not found", weight_name))?;

        rms_norm::qk_norm_batch(
            input,
            weight_bytes,
            weight_type,
            n_heads,
            head_dim,
            n_tokens,
            output,
            eps,
        )
    }

    /// Add bias to output if bias tensor exists
    pub(crate) fn add_bias(
        &self,
        output: &mut [f32],
        bias_name: &str,
    ) -> Result<(), String> {
        if let Some(bias_data) = self.model.get_tensor(bias_name) {
            if bias_data.len() == output.len() * 4 {
                // F32 bias
                let bias: &[f32] = unsafe {
                    std::slice::from_raw_parts(
                        bias_data.as_ptr() as *const f32,
                        output.len(),
                    )
                };
                for i in 0..output.len() {
                    output[i] += bias[i];
                }
            } else if bias_data.len() == output.len() * 2 {
                // F16 bias
                let bias_f16: &[half::f16] = unsafe {
                    std::slice::from_raw_parts(
                        bias_data.as_ptr() as *const half::f16,
                        output.len(),
                    )
                };
                for i in 0..output.len() {
                    output[i] += bias_f16[i].to_f32();
                }
            }
        }
        Ok(())
    }

    /// Add bias to output if bias tensor exists (batch version)
    fn add_bias_batch(
        &self,
        output: &mut [f32],
        bias_name: &str,
        n_tokens: usize,
    ) -> Result<(), String> {
        if let Some(bias_data) = self.model.get_tensor(bias_name) {
            let feature_size = output.len() / n_tokens;
            if bias_data.len() == feature_size * 4 {
                // F32 bias
                let bias: &[f32] = unsafe {
                    std::slice::from_raw_parts(
                        bias_data.as_ptr() as *const f32,
                        feature_size,
                    )
                };
                for t in 0..n_tokens {
                    let offset = t * feature_size;
                    for i in 0..feature_size {
                        output[offset + i] += bias[i];
                    }
                }
            }
        }
        Ok(())
    }

    fn linear(
        &self,
        input: &[f32],
        weight_name: &str,
        output: &mut [f32],
    ) -> Result<(), String> {
        let tensor = self
            .model
            .get_tensor_meta(weight_name)
            .ok_or(format!("Weight '{}' not found", weight_name))?;

        let weight_data = self
            .model
            .get_tensor(weight_name)
            .ok_or(format!("Weight data '{}' not found", weight_name))?;

        let stride = tensor.strides.get(1).copied().unwrap_or(0) as usize;
        let dims = &tensor.dims;
        let in_features = dims.get(0).copied().unwrap_or(0) as usize;
        let out_features = dims.get(1).copied().unwrap_or(0) as usize;

        linear::linear_f32(
            input,
            weight_data,
            tensor.quant_type,
            stride,
            output,
            self.n_threads,
        )
    }

    fn linear_quantized_with_threads(
        &self,
        quant_format: QuantFormat,
        _in_features: usize,
        weight_name: &str,
        output: &mut [f32],
        n_threads: usize,
    ) -> Result<(), String> {
        let tensor = self
            .model
            .get_tensor_meta(weight_name)
            .ok_or(format!("Weight '{}' not found", weight_name))?;

        let weight_data = self
            .model
            .get_tensor(weight_name)
            .ok_or(format!("Weight data '{}' not found", weight_name))?;

        let stride = tensor.strides.get(1).copied().unwrap_or(0) as usize;

        match quant_format {
            QuantFormat::Q8_0 | QuantFormat::Q8_0x4 => linear::linear_q8_0(
                &self.quant_buf.q8_0,
                self.quant_buf.q8_0.len() * QK8_0,
                weight_data,
                tensor.quant_type,
                stride,
                output,
                n_threads,
            ),
            QuantFormat::Q8_K | QuantFormat::Q8_Kx4 => linear::linear_q8_k(
                &self.quant_buf.q8_k,
                self.quant_buf.q8_k.len() * QK_K,
                weight_data,
                tensor.quant_type,
                stride,
                output,
                n_threads,
            ),
            QuantFormat::None => Err("No quantized input available".into()),
        }
    }

    fn linear_quantized(
        &self,
        quant_format: QuantFormat,
        in_features: usize,
        weight_name: &str,
        output: &mut [f32],
    ) -> Result<(), String> {
        self.linear_quantized_with_threads(
            quant_format,
            in_features,
            weight_name,
            output,
            self.n_threads,
        )
    }

    /// Execute multiple GEMV operations with single synchronization
    /// Reduces thread pool sync overhead from N to 1
    pub(crate) fn linear_quantized_batch_graph(
        &self,
        quant_format: QuantFormat,
        in_features: usize,
        weight_names: &[&str],
        outputs: &mut [&mut [f32]],
    ) -> Result<(), String> {
        if weight_names.len() != outputs.len() {
            return Err("weight_names and outputs length mismatch".into());
        }

        let nb = match quant_format {
            QuantFormat::Q8_K | QuantFormat::Q8_Kx4 => {
                (in_features + QK_K - 1) / QK_K
            }
            QuantFormat::Q8_0 | QuantFormat::Q8_0x4 => {
                (in_features + QK8_0 - 1) / QK8_0
            }
            QuantFormat::None => return Err("No quantized input".into()),
        };

        // Collect GEMV operations
        let mut gemv_ops: Vec<crate::backend::arm::gemv::GemvOp> = Vec::new();

        for (i, weight_name) in weight_names.iter().enumerate() {
            let tensor = self
                .model
                .get_tensor_meta(weight_name)
                .ok_or(format!("Weight '{}' not found", weight_name))?;

            let weight_data = self
                .model
                .get_tensor(weight_name)
                .ok_or(format!("Weight data '{}' not found", weight_name))?;

            let stride = tensor.strides.get(1).copied().unwrap_or(0) as usize;
            let out_features = outputs[i].len();
            let quant_type = tensor.quant_type;

            let row_stride = if stride > 0 {
                stride
            } else {
                match quant_format {
                    QuantFormat::Q8_K | QuantFormat::Q8_Kx4 => match quant_type
                    {
                        crate::types::QuantType::Q5_K => {
                            nb * std::mem::size_of::<crate::types::BlockQ5_K>()
                        }
                        crate::types::QuantType::Q4_K => {
                            nb * std::mem::size_of::<crate::types::BlockQ4_K>()
                        }
                        crate::types::QuantType::Q6_K => {
                            nb * std::mem::size_of::<crate::types::BlockQ6_K>()
                        }
                        _ => {
                            nb * std::mem::size_of::<crate::types::BlockQ5_K>()
                        }
                    },
                    QuantFormat::Q8_0 | QuantFormat::Q8_0x4 => {
                        nb * std::mem::size_of::<crate::types::BlockQ8_0>()
                    }
                    QuantFormat::None => {
                        return Err("No quantized input".into());
                    }
                }
            };

            let input_ptr = match quant_format {
                QuantFormat::Q8_K | QuantFormat::Q8_Kx4 => {
                    self.quant_buf.q8_k.as_ptr() as *const u8
                }
                QuantFormat::Q8_0 | QuantFormat::Q8_0x4 => {
                    self.quant_buf.q8_0.as_ptr() as *const u8
                }
                QuantFormat::None => return Err("No quantized input".into()),
            };

            // Create GemvOp with quant_type and pre-computed vec_dot function
            let op = crate::backend::arm::gemv::GemvOp::new(
                weight_data.as_ptr(),
                input_ptr,
                outputs[i].as_mut_ptr(),
                out_features,
                row_stride,
                nb,
                quant_type,
            )
            .ok_or_else(|| {
                format!("Unsupported quant type: {:?}", quant_type)
            })?;

            gemv_ops.push(op);
        }

        // Convert to GraphOps and execute with barrier synchronization
        // Reuse graph_executor to avoid per-call allocation
        let graph_ops: Vec<crate::backend::thread_pool::GraphOp> = gemv_ops
            .iter()
            .map(crate::backend::arm::gemv::gemv_to_graph_op)
            .collect();

        // Use pre-allocated GraphExecutor for barrier-synchronized execution
        unsafe { self.graph_executor.execute(&graph_ops) };

        Ok(())
    }

    /// Batch linear with quantized input using tiled GEMV
    fn linear_quantized_batch(
        &self,
        quant_format: QuantFormat,
        in_features: usize,
        n_tokens: usize,
        weight_name: &str,
        output: &mut [f32],
    ) -> Result<(), String> {
        let tensor = self
            .model
            .get_tensor_meta(weight_name)
            .ok_or(format!("Weight '{}' not found", weight_name))?;

        let weight_data = self
            .model
            .get_tensor(weight_name)
            .ok_or(format!("Weight data '{}' not found", weight_name))?;

        let stride = tensor.strides.get(1).copied().unwrap_or(0) as usize;
        let out_features = output.len() / n_tokens;

        match quant_format {
            QuantFormat::Q8_0 | QuantFormat::Q8_0x4 => {
                linear::linear_q8_0_batch(
                    &self.quant_buf_batch.q8_0,
                    weight_data,
                    stride,
                    output,
                    out_features,
                    in_features,
                    n_tokens,
                    self.n_threads_batch,
                )
            }
            QuantFormat::Q8_K | QuantFormat::Q8_Kx4 => {
                linear::linear_q8_k_batch(
                    &self.quant_buf_batch.q8_k,
                    weight_data,
                    tensor.quant_type,
                    stride,
                    output,
                    out_features,
                    in_features,
                    n_tokens,
                    self.n_threads_batch,
                )?;
                Ok(())
            }
            QuantFormat::None => Err("No quantized input available".into()),
        }
    }

    /// Execute multiple GEMM operations with single synchronization (for prefill)
    /// Reduces thread pool sync overhead from N to 1
    fn linear_gemm_batch_graph(
        &self,
        quant_format: QuantFormat,
        in_features: usize,
        n_tokens: usize,
        weight_names: &[&str],
        outputs: &mut [&mut [f32]],
    ) -> Result<(), String> {
        if weight_names.len() != outputs.len() {
            return Err("weight_names and outputs length mismatch".into());
        }

        // Check if interleaved GEMM is applicable for Q8_0 format (Q4_0, IQ4_NL)
        // Requirements: n_tokens % 4 == 0 and all out_features % 4 == 0
        if quant_format == QuantFormat::Q8_0 && n_tokens % 4 == 0 {
            let all_q8_0_supported =
                weight_names.iter().all(|name| {
                    if let Some(tensor) = self.model.get_tensor_meta(name) {
                        matches!(
                            tensor.quant_type,
                            QuantType::Q4_0 | QuantType::IQ4_NL
                        )
                    } else {
                        false
                    }
                }) && outputs.iter().all(|o| o.len() % n_tokens == 0)
                    && outputs.iter().all(|o| (o.len() / n_tokens) % 4 == 0);

            if all_q8_0_supported {
                return self.linear_gemm_batch_interleaved_q8_0(
                    in_features,
                    n_tokens,
                    weight_names,
                    outputs,
                );
            }
        }

        if quant_format != QuantFormat::Q8_K {
            // Fallback to sequential for other formats
            for (i, weight_name) in weight_names.iter().enumerate() {
                self.linear_quantized_batch(
                    quant_format,
                    in_features,
                    n_tokens,
                    weight_name,
                    outputs[i],
                )?;
            }
            return Ok(());
        }

        // Use kernel dispatch system to select optimal path
        // Each kernel decides if it can handle the request based on format, size, and performance
        use crate::backend::arm::gemm_dispatch::{
            GemmKernel, InputType, select_gemm_kernel,
        };

        // Check if interleaved GEMM is applicable
        let can_use_interleaved = n_tokens % 4 == 0
            && outputs.iter().all(|o| o.len() % n_tokens == 0)
            && outputs.iter().all(|o| (o.len() / n_tokens) % 8 == 0);

        if can_use_interleaved {
            // Use dispatch system to check if interleaved is preferred for all weights
            let all_prefer_interleaved = weight_names.iter().all(|name| {
                if let Some(tensor) = self.model.get_tensor_meta(name) {
                    let out_features = outputs[0].len() / n_tokens;
                    let kernel = select_gemm_kernel(
                        tensor.quant_type,
                        InputType::Q8_K,
                        out_features,
                        in_features,
                        n_tokens,
                        self.n_threads_batch,
                    );
                    kernel == GemmKernel::Interleaved
                } else {
                    false
                }
            });

            if all_prefer_interleaved {
                return self.linear_gemm_batch_interleaved(
                    in_features,
                    n_tokens,
                    weight_names,
                    outputs,
                );
            }
        }

        let nb = in_features / QK_K;
        let q8_k_input = &self.quant_buf_batch.q8_k;

        // Use interleaved GEMM for better performance
        // (removed single GEMM shortcut to ensure interleaved path is used)

        // Multi-GEMM path: use arena to avoid heap allocation
        let n_ops = weight_names.len();
        let gemm_ops: &mut [crate::backend::arm::gemm::GemmOp] =
            self.arena.alloc_zeroed(n_ops);

        for (i, weight_name) in weight_names.iter().enumerate() {
            let tensor = self
                .model
                .get_tensor_meta(weight_name)
                .ok_or(format!("Weight '{}' not found", weight_name))?;

            let weight_data = self
                .model
                .get_tensor(weight_name)
                .ok_or(format!("Weight data '{}' not found", weight_name))?;

            let stride = tensor.strides.get(1).copied().unwrap_or(0) as usize;
            let out_features = outputs[i].len() / n_tokens;
            let quant_type = tensor.quant_type;

            gemm_ops[i] = crate::backend::arm::gemm::GemmOp::new(
                weight_data,
                stride,
                q8_k_input,
                outputs[i],
                out_features,
                in_features,
                n_tokens,
                quant_type,
            );
        }

        // Calculate total chunks
        let total_chunks: usize = gemm_ops.iter().map(|op| op.n_chunks()).sum();

        // Create wrapper struct to pass slice pointer + length
        let ops_wrapper = crate::backend::arm::gemm::GemmOpsPtr {
            ptr: gemm_ops.as_ptr(),
            len: n_ops,
        };

        // Use graph executor for single synchronization
        let graph_op = crate::backend::thread_pool::GraphOp::new(
            total_chunks,
            crate::backend::arm::gemm::gemm_graph_work_fn,
            &ops_wrapper as *const _ as *const u8,
        );

        // Execute with barrier synchronization
        unsafe {
            self.graph_executor.execute(&[graph_op]);
        }

        Ok(())
    }

    /// Interleaved GEMM path for Q4_0 and IQ4_NL weights (uses Q8_0 input format)
    /// Requires: n_tokens % 4 == 0, out_features % 4 == 0
    #[cfg(target_arch = "aarch64")]
    fn linear_gemm_batch_interleaved_q8_0(
        &self,
        in_features: usize,
        n_tokens: usize,
        weight_names: &[&str],
        outputs: &mut [&mut [f32]],
    ) -> Result<(), String> {
        use crate::backend::arm::interleaved_gemm::{
            gemm_iq4_nl_x8_q8_0_x4, gemm_q4_0_4x4_q8_0,
        };
        use crate::backend::arm::repack::{
            repack_input_q8_0, repack_weight_iq4_nl_x8, repack_weight_q4_0,
        };
        use crate::types::{BlockIQ4NL, BlockQ4_0};

        let nb = in_features / QK8_0;
        let q8_0_input = &self.quant_buf_batch.q8_0;

        // Repack input to interleaved format (4 tokens per group)
        let input_interleaved =
            repack_input_q8_0(q8_0_input, n_tokens, in_features);

        // Process each weight
        for (i, weight_name) in weight_names.iter().enumerate() {
            let tensor = self
                .model
                .get_tensor_meta(weight_name)
                .ok_or(format!("Weight '{}' not found", weight_name))?;

            let out_features = outputs[i].len() / n_tokens;
            let quant_type = tensor.quant_type;

            // Get or create repacked weight from cache
            let key = format!(
                "{}:{}:{}:q8_0",
                weight_name, out_features, in_features
            );
            {
                let mut cache = self.repacked_weights.borrow_mut();
                if !cache.contains_key(&key) {
                    let weight_data =
                        self.model.get_tensor(weight_name).ok_or(format!(
                            "Weight data '{}' not found",
                            weight_name
                        ))?;

                    let repacked = match quant_type {
                        QuantType::Q4_0 => {
                            let weights: &[BlockQ4_0] = unsafe {
                                std::slice::from_raw_parts(
                                    weight_data.as_ptr() as *const BlockQ4_0,
                                    out_features * nb,
                                )
                            };
                            RepackedWeight::Q4_0(repack_weight_q4_0(
                                weights,
                                out_features,
                                in_features,
                            ))
                        }
                        QuantType::IQ4_NL => {
                            let weights: &[BlockIQ4NL] = unsafe {
                                std::slice::from_raw_parts(
                                    weight_data.as_ptr() as *const BlockIQ4NL,
                                    out_features * nb,
                                )
                            };
                            RepackedWeight::IQ4_NL(repack_weight_iq4_nl_x8(
                                weights,
                                out_features,
                                in_features,
                            ))
                        }
                        _ => {
                            return Err(format!(
                                "Unsupported quant type {:?} for Q8_0 interleaved GEMM",
                                quant_type
                            ));
                        }
                    };
                    cache.insert(key.clone(), repacked);
                }
            }

            // Get cached repacked weight
            let cache = self.repacked_weights.borrow();
            let repacked = cache.get(&key).unwrap();

            match (quant_type, repacked) {
                (QuantType::Q4_0, RepackedWeight::Q4_0(weights)) => unsafe {
                    gemm_q4_0_4x4_q8_0(
                        weights,
                        &input_interleaved,
                        outputs[i],
                        out_features,
                        in_features,
                        n_tokens,
                        self.n_threads_batch,
                    );
                },
                (QuantType::IQ4_NL, RepackedWeight::IQ4_NL(weights)) => unsafe {
                    gemm_iq4_nl_x8_q8_0_x4(
                        weights,
                        &input_interleaved,
                        outputs[i],
                        out_features,
                        in_features,
                        n_tokens,
                        self.n_threads_batch,
                    );
                },
                _ => {
                    return Err(format!(
                        "Quant type mismatch for weight '{}'",
                        weight_name
                    ));
                }
            }
        }

        Ok(())
    }

    /// Interleaved GEMM path for batch inference
    /// Requires: n_tokens % 4 == 0, out_features % 8 == 0
    #[cfg(target_arch = "aarch64")]
    fn linear_gemm_batch_interleaved(
        &self,
        in_features: usize,
        n_tokens: usize,
        weight_names: &[&str],
        outputs: &mut [&mut [f32]],
    ) -> Result<(), String> {
        use crate::backend::arm::interleaved_gemm::{
            gemm_q4_k_x8_q8_k_x4, gemm_q5_k_x8_q8_k_x4, gemm_q6_k_x8_q8_k_x4,
        };
        use crate::backend::arm::repack::{
            repack_input_q8_k, repack_weight_q4_k, repack_weight_q5_k,
            repack_weight_q6_k,
        };
        use crate::types::{BlockQ4_K, BlockQ5_K, BlockQ6_K};

        let nb = in_features / QK_K;
        let q8_k_input = &self.quant_buf_batch.q8_k;

        // Get or create cached repacked input
        // Key: (in_features, n_tokens) - same input is reused for gate and up projections
        let input_key = (in_features, n_tokens);
        {
            let mut cache = self.repacked_input.borrow_mut();
            if !cache.contains_key(&input_key) {
                let repacked =
                    repack_input_q8_k(q8_k_input, n_tokens, in_features);
                cache.insert(input_key, repacked);
            }
        }
        let cache = self.repacked_input.borrow();
        let input_interleaved = cache.get(&input_key).unwrap();

        // Process each weight
        for (i, weight_name) in weight_names.iter().enumerate() {
            let tensor = self
                .model
                .get_tensor_meta(weight_name)
                .ok_or(format!("Weight '{}' not found", weight_name))?;

            let out_features = outputs[i].len() / n_tokens;
            let quant_type = tensor.quant_type;

            // Get or create repacked weight from cache
            let key =
                format!("{}:{}:{}", weight_name, out_features, in_features);
            {
                let mut cache = self.repacked_weights.borrow_mut();
                if !cache.contains_key(&key) {
                    let weight_data =
                        self.model.get_tensor(weight_name).ok_or(format!(
                            "Weight data '{}' not found",
                            weight_name
                        ))?;

                    let repacked = match quant_type {
                        QuantType::Q4_K => {
                            let weights: &[BlockQ4_K] = unsafe {
                                std::slice::from_raw_parts(
                                    weight_data.as_ptr() as *const BlockQ4_K,
                                    out_features * nb,
                                )
                            };
                            RepackedWeight::Q4_K(repack_weight_q4_k(
                                weights,
                                out_features,
                                in_features,
                            ))
                        }
                        QuantType::Q5_K => {
                            let weights: &[BlockQ5_K] = unsafe {
                                std::slice::from_raw_parts(
                                    weight_data.as_ptr() as *const BlockQ5_K,
                                    out_features * nb,
                                )
                            };
                            RepackedWeight::Q5_K(repack_weight_q5_k(
                                weights,
                                out_features,
                                in_features,
                            ))
                        }
                        QuantType::Q6_K => {
                            let weights: &[BlockQ6_K] = unsafe {
                                std::slice::from_raw_parts(
                                    weight_data.as_ptr() as *const BlockQ6_K,
                                    out_features * nb,
                                )
                            };
                            RepackedWeight::Q6_K(repack_weight_q6_k(
                                weights,
                                out_features,
                                in_features,
                            ))
                        }
                        _ => {
                            return Err(format!(
                                "Unsupported quant type {:?} for interleaved GEMM",
                                quant_type
                            ));
                        }
                    };
                    cache.insert(key.clone(), repacked);
                }
            }

            // Get cached repacked weight
            let cache = self.repacked_weights.borrow();
            let repacked = cache.get(&key).unwrap();

            match (quant_type, repacked) {
                (QuantType::Q4_K, RepackedWeight::Q4_K(weights)) => unsafe {
                    gemm_q4_k_x8_q8_k_x4(
                        weights,
                        &input_interleaved,
                        outputs[i],
                        out_features,
                        in_features,
                        n_tokens,
                        self.n_threads_batch,
                    );
                },
                (QuantType::Q5_K, RepackedWeight::Q5_K(weights)) => unsafe {
                    gemm_q5_k_x8_q8_k_x4(
                        weights,
                        &input_interleaved,
                        outputs[i],
                        out_features,
                        in_features,
                        n_tokens,
                        self.n_threads_batch,
                    );
                },
                (QuantType::Q6_K, RepackedWeight::Q6_K(weights)) => unsafe {
                    gemm_q6_k_x8_q8_k_x4(
                        weights,
                        &input_interleaved,
                        outputs[i],
                        out_features,
                        in_features,
                        n_tokens,
                        self.n_threads_batch,
                    );
                },
                _ => {
                    return Err(format!(
                        "Quant type mismatch for weight '{}'",
                        weight_name
                    ));
                }
            }
        }

        Ok(())
    }

    /// Interleaved GEMM with fused quantization: F32 input -> Q8_Kx4 -> GEMM
    /// This is the optimized path matching reference implementation
    /// Requires: n_tokens % 4 == 0, out_features % 8 == 0
    #[cfg(target_arch = "aarch64")]
    fn linear_gemm_batch_interleaved_fused(
        &self,
        input: &[f32], // F32 input: [n_tokens * in_features]
        in_features: usize,
        n_tokens: usize,
        weight_names: &[&str],
        outputs: &mut [&mut [f32]],
    ) -> Result<(), String> {
        use crate::backend::arm::interleaved_gemm::{
            gemm_q4_k_x8_q8_k_x4, gemm_q5_k_x8_q8_k_x4, gemm_q6_k_x8_q8_k_x4,
        };
        use crate::backend::arm::quant::quantize_f32_to_q8_k_x4_neon_wrapper;
        use crate::backend::arm::repack::{
            repack_weight_q4_k, repack_weight_q5_k, repack_weight_q6_k,
        };
        use crate::types::{BlockQ4_K, BlockQ5_K, BlockQ6_K, BlockQ8_Kx4};

        assert!(
            n_tokens % 4 == 0,
            "n_tokens must be multiple of 4 for interleaved GEMM"
        );
        assert!(in_features % QK_K == 0, "in_features must be multiple of 256");

        let nb = in_features / QK_K;
        let n_token_groups = n_tokens / 4;

        // Allocate interleaved input buffer (will be optimized away or reused)
        let mut input_interleaved: Vec<BlockQ8_Kx4> =
            vec![unsafe { std::mem::zeroed() }; n_token_groups * nb];

        // Fused quantization: F32 -> Q8_Kx4
        // Process each group of 4 tokens
        for g in 0..n_token_groups {
            let token_start = g * 4;
            // Input for this group: 4 tokens * in_features elements
            let group_input = &input
                [token_start * in_features..(token_start + 4) * in_features];
            let group_output = &mut input_interleaved[g * nb..(g + 1) * nb];

            quantize_f32_to_q8_k_x4_neon_wrapper(
                group_input,
                group_output,
                in_features,
            );
        }

        // Process each weight
        for (i, weight_name) in weight_names.iter().enumerate() {
            let tensor = self
                .model
                .get_tensor_meta(weight_name)
                .ok_or(format!("Weight '{}' not found", weight_name))?;

            let out_features = outputs[i].len() / n_tokens;
            let quant_type = tensor.quant_type;

            // Get or create repacked weight from cache
            let key = format!(
                "{}:{}:{}:fused",
                weight_name, out_features, in_features
            );
            {
                let mut cache = self.repacked_weights.borrow_mut();
                if !cache.contains_key(&key) {
                    let weight_data =
                        self.model.get_tensor(weight_name).ok_or(format!(
                            "Weight data '{}' not found",
                            weight_name
                        ))?;

                    let repacked = match quant_type {
                        QuantType::Q4_K => {
                            let weights: &[BlockQ4_K] = unsafe {
                                std::slice::from_raw_parts(
                                    weight_data.as_ptr() as *const BlockQ4_K,
                                    out_features * nb,
                                )
                            };
                            RepackedWeight::Q4_K(repack_weight_q4_k(
                                weights,
                                out_features,
                                in_features,
                            ))
                        }
                        QuantType::Q5_K => {
                            let weights: &[BlockQ5_K] = unsafe {
                                std::slice::from_raw_parts(
                                    weight_data.as_ptr() as *const BlockQ5_K,
                                    out_features * nb,
                                )
                            };
                            RepackedWeight::Q5_K(repack_weight_q5_k(
                                weights,
                                out_features,
                                in_features,
                            ))
                        }
                        QuantType::Q6_K => {
                            let weights: &[BlockQ6_K] = unsafe {
                                std::slice::from_raw_parts(
                                    weight_data.as_ptr() as *const BlockQ6_K,
                                    out_features * nb,
                                )
                            };
                            RepackedWeight::Q6_K(repack_weight_q6_k(
                                weights,
                                out_features,
                                in_features,
                            ))
                        }
                        _ => {
                            return Err(format!(
                                "Unsupported quant type {:?} for interleaved GEMM",
                                quant_type
                            ));
                        }
                    };
                    cache.insert(key.clone(), repacked);
                }
            }

            // Get cached repacked weight
            let cache = self.repacked_weights.borrow();
            let repacked = cache.get(&key).unwrap();

            match (quant_type, repacked) {
                (QuantType::Q4_K, RepackedWeight::Q4_K(weights)) => unsafe {
                    gemm_q4_k_x8_q8_k_x4(
                        weights,
                        &input_interleaved,
                        outputs[i],
                        out_features,
                        in_features,
                        n_tokens,
                        self.n_threads_batch,
                    );
                },
                (QuantType::Q5_K, RepackedWeight::Q5_K(weights)) => unsafe {
                    gemm_q5_k_x8_q8_k_x4(
                        weights,
                        &input_interleaved,
                        outputs[i],
                        out_features,
                        in_features,
                        n_tokens,
                        self.n_threads_batch,
                    );
                },
                (QuantType::Q6_K, RepackedWeight::Q6_K(weights)) => unsafe {
                    gemm_q6_k_x8_q8_k_x4(
                        weights,
                        &input_interleaved,
                        outputs[i],
                        out_features,
                        in_features,
                        n_tokens,
                        self.n_threads_batch,
                    );
                },
                _ => {
                    return Err(format!(
                        "Quant type mismatch for weight '{}'",
                        weight_name
                    ));
                }
            }
        }

        Ok(())
    }

    #[cfg(not(target_arch = "aarch64"))]
    #[cfg(not(target_arch = "aarch64"))]
    fn linear_gemm_batch_interleaved(
        &self,
        _in_features: usize,
        _n_tokens: usize,
        _weight_names: &[&str],
        _outputs: &mut [&mut [f32]],
    ) -> Result<(), String> {
        unreachable!("Interleaved GEMM only available on aarch64")
    }

    /// Batch linear with F32 input
    fn linear_batch(
        &mut self,
        input: &[f32],
        n_tokens: usize,
        weight_name: &str,
        output: &mut [f32],
    ) -> Result<(), String> {
        let tensor = self
            .model
            .get_tensor_meta(weight_name)
            .ok_or(format!("Weight '{}' not found", weight_name))?;

        let weight_data = self
            .model
            .get_tensor(weight_name)
            .ok_or(format!("Weight data '{}' not found", weight_name))?;

        let stride = tensor.strides.get(1).copied().unwrap_or(0) as usize;
        let out_features = output.len() / n_tokens;
        let in_features = input.len() / n_tokens;

        linear::linear_f32_batch(
            input,
            weight_data,
            tensor.quant_type,
            stride,
            output,
            out_features,
            in_features,
            n_tokens,
            self.n_threads_batch,
            &mut self.quant_buf_batch.q8_0,
            &mut self.quant_buf_batch.q8_k,
        )
    }
}

impl ForwardExecutor {
    pub(crate) fn get_weight_quant_type(&self, weight_name: &str) -> QuantType {
        self.model
            .get_tensor_meta(weight_name)
            .map(|t| t.quant_type)
            .unwrap_or(QuantType::F32)
    }

    fn final_norm(&mut self) -> Result<(), String> {
        let config = self.model.config();
        let eps = config.rms_norm_eps;

        let tensor = self.model.get_tensor_meta("output_norm.weight");
        let weight_data = self.model.get_tensor("output_norm.weight");

        let weight_type =
            tensor.map(|t| t.quant_type).unwrap_or(QuantType::F32);
        let weight_bytes =
            weight_data.as_deref().ok_or("output_norm.weight not found")?;

        // Need to clone because rms_norm needs separate input/output
        let input = self.hidden_buf.clone();
        rms_norm::rms_norm(
            &input,
            weight_bytes,
            weight_type,
            &mut self.hidden_buf,
            eps,
        )
    }

    fn output_projection(&mut self) -> Result<(), String> {
        let config = self.model.config();
        let hidden_size = self.hidden_buf.len();

        // Try output.weight or lm_head.weight, fallback to token_embd.weight
        let output_tensor = self
            .model
            .get_tensor_meta("output.weight")
            .or_else(|| self.model.get_tensor_meta("lm_head.weight"))
            .or_else(|| self.model.get_tensor_meta("token_embd.weight"))
            .ok_or("No output or embedding weights found")?;

        let output_data = self
            .model
            .get_tensor(&output_tensor.name)
            .ok_or("Output weight data not found")?;

        self.logits_buf.fill(0.0);

        // For token_embd.weight (shared weights), dims are [hidden_size, vocab_size]
        // For output projection: logits[j] = dot(hidden, embd[:, j])
        let quant_type = output_tensor.quant_type;
        let vocab_size =
            output_tensor.dims.get(1).copied().unwrap_or(0) as usize;
        let actual_hidden =
            output_tensor.dims.get(0).copied().unwrap_or(0) as usize;
        let nb = (actual_hidden + QK_K - 1) / QK_K;

        if matches!(
            quant_type,
            QuantType::Q4_K | QuantType::Q5_K | QuantType::Q6_K
        ) {
            // Quantize hidden state
            self.quant_buf.resize(actual_hidden, QuantFormat::Q8_K);
            quant::quantize_q8_k(&self.hidden_buf, &mut self.quant_buf.q8_k);

            // Use multi-threaded GEMV for output projection
            // stride_1 is the row stride (bytes between each vocab entry)
            let stride_1 =
                output_tensor.strides.get(1).copied().unwrap_or(0) as usize;

            linear::linear_q8_k(
                &self.quant_buf.q8_k,
                actual_hidden,
                output_data,
                quant_type,
                stride_1,
                &mut self.logits_buf,
                self.n_threads,
            )?;
        } else if matches!(quant_type, QuantType::Q4_0 | QuantType::Q8_0) {
            self.quant_buf.resize(hidden_size, QuantFormat::Q8_0);
            quant::quantize_q8_0(&self.hidden_buf, &mut self.quant_buf.q8_0);
            linear::linear_q8_0(
                &self.quant_buf.q8_0,
                hidden_size,
                output_data,
                quant_type,
                0, // stride is now ignored
                &mut self.logits_buf,
                self.n_threads,
            )?;
        } else {
            linear::linear_f32(
                &self.hidden_buf,
                output_data,
                quant_type,
                0, // stride is now ignored
                &mut self.logits_buf,
                self.n_threads,
            )?;
        }

        Ok(())
    }

    /// Batch final norm - only process the last token
    fn final_norm_batch(&mut self, n_tokens: usize) -> Result<(), String> {
        let config = self.model.config();
        let hidden_size = config.hidden_size;

        // Only norm the last token's hidden state
        let last_token_start = (n_tokens - 1) * hidden_size;
        let last_hidden = &self.hidden_buf_batch
            [last_token_start..last_token_start + hidden_size];
        self.hidden_buf.copy_from_slice(last_hidden);

        // Use existing final_norm
        self.final_norm()?;

        // Copy back to batch buffer
        self.hidden_buf_batch[last_token_start..last_token_start + hidden_size]
            .copy_from_slice(&self.hidden_buf);
        Ok(())
    }

    /// Batch output projection - only process the last token
    fn output_projection_batch(&mut self) -> Result<(), String> {
        // Use hidden_buf which was set by final_norm_batch
        self.output_projection()
    }

    pub fn sample(&self, logits: &[f32], temperature: f32) -> u32 {
        if temperature == 0.0 {
            logits
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
                .map(|(i, _)| i as u32)
                .unwrap_or(0)
        } else {
            let max_logit =
                logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<f32> = logits
                .iter()
                .map(|&l| ((l - max_logit) / temperature).exp())
                .collect();
            let sum: f32 = probs.iter().sum();
            for p in &mut probs {
                *p /= sum;
            }

            use rand::Rng;
            let mut rng = rand::thread_rng();
            let r: f32 = rng.r#gen();
            let mut cumsum = 0.0;
            for (i, &p) in probs.iter().enumerate() {
                cumsum += p;
                if cumsum >= r {
                    return i as u32;
                }
            }
            (probs.len() - 1) as u32
        }
    }

    pub fn generate(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        temperature: f32,
    ) -> Vec<u32> {
        let mut tokens = prompt_tokens.to_vec();

        // Use batch forward for prefill (more efficient)
        if self.forward_batch(prompt_tokens).is_err() {
            // Fallback to single token processing if batch fails
            for (i, &token) in prompt_tokens.iter().enumerate() {
                if self.forward(token).is_err() {
                    log::error!("Prefill error at token {}", i);
                    return tokens;
                }
            }
        }

        for _ in 0..max_new_tokens {
            let next_token = {
                let logits = &self.logits_buf;
                let token = self.sample(logits, temperature);
                token
            };
            tokens.push(next_token);

            if self.forward(next_token).is_err() {
                break;
            }
        }

        tokens
    }
}

// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

// Layer-level GEMV graph execution for reduced synchronization overhead
// Inspired by reference implementation's ggml_compute_graph approach

use crate::backend::arm::gemv::GemvOp;
use crate::backend::thread_pool::parallel_stealing_raw;
use crate::types::BlockQ8_K;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Input source for a GEMV operation
#[derive(Clone, Copy)]
pub enum GemvInputSource {
    /// Use the shared quantized input buffer (normed_attn or normed_ffn)
    SharedInput,
    /// Use a separate pre-quantized buffer (attn_output_q8k or gate_q8k)
    PreQuantized { buf: *const BlockQ8_K, nb: usize },
    /// F32 input that needs quantization (will use pre-allocated buffer)
    F32Input { buf: *const f32, len: usize },
}

/// A single GEMV operation with all metadata
#[repr(C)]
pub struct LayerGemvOp {
    pub weights: *const u8,
    pub output: *mut f32,
    pub out_features: usize,
    pub row_stride: usize,
    /// For shared input: nb blocks
    /// For pre-quantized: already set
    pub nb: usize,
    /// Quantization type determines vec_dot function
    pub quant_type: crate::types::QuantType,
    /// Input source
    pub input_src: GemvInputSource,
    /// Pre-computed vec_dot function
    pub vec_dot_fn: unsafe fn(*const u8, *const u8, usize) -> f32,
}

/// Layer graph execution context
/// Pre-allocated buffers and metadata for executing all GEMVs in a layer
pub struct LayerGraph {
    n_threads: usize,
    /// Pre-allocated operation descriptors (one per layer, reused)
    ops: Vec<LayerGemvOp>,
    /// Counter for work stealing across all operations
    counter: AtomicUsize,
}

impl LayerGraph {
    pub fn new(n_threads: usize) -> Self {
        Self {
            n_threads,
            ops: Vec::with_capacity(7), // Q, K, V, O, Gate, Up, Down
            counter: AtomicUsize::new(0),
        }
    }

    /// Clear operations for new layer
    pub fn clear(&mut self) {
        self.ops.clear();
    }

    /// Add a GEMV operation to the graph
    pub fn add_op(&mut self, op: LayerGemvOp) {
        self.ops.push(op);
    }

    /// Execute all operations with a single synchronization
    /// Operations are executed in order but with work stealing across all chunks
    ///
    /// # Safety
    /// All pointers in ops must be valid
    pub unsafe fn execute(&self) {
        if self.ops.is_empty() {
            return;
        }

        // Calculate total chunks across all operations
        let chunk_size = 64;
        let mut chunk_offsets = Vec::with_capacity(self.ops.len() + 1);
        let mut total_chunks = 0;
        for op in &self.ops {
            let n_chunks = (op.out_features + chunk_size - 1) / chunk_size;
            chunk_offsets.push(total_chunks);
            total_chunks += n_chunks;
        }
        chunk_offsets.push(total_chunks);

        if total_chunks == 0 {
            return;
        }

        // Initialize counter for work stealing
        self.counter.store(0, Ordering::Relaxed);

        // Work function that dispatches to correct op
        unsafe fn work_fn(global_chunk: usize, _tid: usize, data: *const u8) {
            let graph = &*(data as *const LayerGraph);
            let chunk_size = 64;

            // Calculate op_idx from global_chunk
            let ops_slice = &graph.ops;
            let mut chunks_before = 0usize;
            let mut found_op_idx = 0;

            for (i, op) in ops_slice.iter().enumerate() {
                let n_chunks = (op.out_features + chunk_size - 1) / chunk_size;
                if global_chunk < chunks_before + n_chunks {
                    found_op_idx = i;
                    break;
                }
                chunks_before += n_chunks;
            }

            let op = &ops_slice[found_op_idx];
            let local_chunk = global_chunk - chunks_before;

            let row_start = local_chunk * chunk_size;
            let row_end = (row_start + chunk_size).min(op.out_features);

            let vec_dot = op.vec_dot_fn;

            // Get input pointer based on source
            let input_ptr = match op.input_src {
                GemvInputSource::SharedInput => {
                    // This would need the shared input buffer
                    std::ptr::null()
                }
                GemvInputSource::PreQuantized { buf, .. } => buf as *const u8,
                GemvInputSource::F32Input { .. } => {
                    // Would need to quantize first
                    std::ptr::null()
                }
            };

            for i in row_start..row_end {
                let row_ptr = op.weights.add(i * op.row_stride);
                *op.output.add(i) = vec_dot(row_ptr, input_ptr, op.nb);
            }
        }

        // Single batch execution
        parallel_stealing_raw(
            total_chunks,
            self.n_threads,
            work_fn,
            self as *const _ as *const u8,
        );
    }
}

/// Two-phase layer execution:
/// Phase 1: Q/K/V (shared input)
/// Phase 2: Output (depends on attention result)
/// Phase 3: Gate/Up (shared input)
/// Phase 4: Down (depends on SwiGLU result)
///
/// This is a placeholder for the full implementation.
/// The key insight is that we can batch Q/K/V and Gate/Up,
/// but Output and Down must wait for their dependencies.
pub struct TwoPhaseLayerExec {
    /// Phase 1: Q/K/V operations (can batch)
    phase1_ops: Vec<GemvOp>,
    /// Phase 2: Output operation (single)
    phase2_op: Option<GemvOp>,
    /// Phase 3: Gate/Up operations (can batch)
    phase3_ops: Vec<GemvOp>,
    /// Phase 4: Down operation (single)
    phase4_op: Option<GemvOp>,
    n_threads: usize,
}

impl TwoPhaseLayerExec {
    pub fn new(n_threads: usize) -> Self {
        Self {
            phase1_ops: Vec::with_capacity(3),
            phase2_op: None,
            phase3_ops: Vec::with_capacity(2),
            phase4_op: None,
            n_threads,
        }
    }

    pub fn clear(&mut self) {
        self.phase1_ops.clear();
        self.phase2_op = None;
        self.phase3_ops.clear();
        self.phase4_op = None;
    }

    /// Add Q/K/V operation (Phase 1)
    pub fn add_qkv(&mut self, op: GemvOp) {
        self.phase1_ops.push(op);
    }

    /// Set Output operation (Phase 2)
    pub fn set_output(&mut self, op: GemvOp) {
        self.phase2_op = Some(op);
    }

    /// Add Gate/Up operation (Phase 3)
    pub fn add_gate_up(&mut self, op: GemvOp) {
        self.phase3_ops.push(op);
    }

    /// Set Down operation (Phase 4)
    pub fn set_down(&mut self, op: GemvOp) {
        self.phase4_op = Some(op);
    }

    /// Execute Phase 1 (Q/K/V batch)
    /// Returns immediately after starting, caller must sync if needed
    pub unsafe fn execute_phase1(&self) {
        if self.phase1_ops.is_empty() {
            return;
        }
        crate::backend::arm::gemv::gemv_batch(&self.phase1_ops, self.n_threads);
    }

    /// Execute Phase 2 (Output single)
    pub unsafe fn execute_phase2(&self) {
        if let Some(ref op) = self.phase2_op {
            let ops = [*op];
            crate::backend::arm::gemv::gemv_batch(&ops, self.n_threads);
        }
    }

    /// Execute Phase 3 (Gate/Up batch)
    pub unsafe fn execute_phase3(&self) {
        if self.phase3_ops.is_empty() {
            return;
        }
        crate::backend::arm::gemv::gemv_batch(&self.phase3_ops, self.n_threads);
    }

    /// Execute Phase 4 (Down single)
    pub unsafe fn execute_phase4(&self) {
        if let Some(ref op) = self.phase4_op {
            let ops = [*op];
            crate::backend::arm::gemv::gemv_batch(&ops, self.n_threads);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_layer_graph_creation() {
        let graph = LayerGraph::new(4);
        assert_eq!(graph.ops.capacity(), 7);
    }

    #[test]
    fn test_two_phase_creation() {
        let exec = TwoPhaseLayerExec::new(4);
        assert!(exec.phase1_ops.is_empty());
        assert!(exec.phase2_op.is_none());
    }
}

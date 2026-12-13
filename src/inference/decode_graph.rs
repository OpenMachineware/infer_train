// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

// Graph-based decode execution with barrier synchronization
// Eliminates per-GEMV thread sync overhead for single-token generation

use crate::backend::thread_pool::{GraphExecutor, GraphOp};
use crate::types::BlockQ8_K;

/// GEMV operation data for graph execution
/// Using separate structs for different quantization types to avoid dynamic dispatch
#[repr(C)]
pub struct GemvQ4KWork {
    pub weights: *const u8,
    pub input: *const BlockQ8_K,
    pub output: *mut f32,
    pub out_features: usize,
    pub row_stride: usize,
    pub nb: usize,
}

#[repr(C)]
pub struct GemvQ5KWork {
    pub weights: *const u8,
    pub input: *const BlockQ8_K,
    pub output: *mut f32,
    pub out_features: usize,
    pub row_stride: usize,
    pub nb: usize,
}

#[repr(C)]
pub struct GemvQ6KWork {
    pub weights: *const u8,
    pub input: *const BlockQ8_K,
    pub output: *mut f32,
    pub out_features: usize,
    pub row_stride: usize,
    pub nb: usize,
}

/// Work function for Q4_K GEMV with work stealing
/// Each thread processes a range of output rows
pub unsafe fn gemv_q4_k_work_fn(chunk: usize, _tid: usize, data: *const u8) {
    let work = &*(data as *const GemvQ4KWork);
    let weights = work.weights;
    let input = std::slice::from_raw_parts(work.input, work.nb);
    let output = std::slice::from_raw_parts_mut(work.output, work.out_features);
    let row_stride = work.row_stride;
    let nb = work.nb;

    // Process one output row (chunk = output index)
    let col_offset = chunk * row_stride;
    let col_blocks: &[crate::types::BlockQ4_K] = std::slice::from_raw_parts(
        weights.add(col_offset) as *const crate::types::BlockQ4_K,
        nb,
    );

    // Compute dot product
    output[chunk] =
        crate::backend::arm::vec_dot::vec_dot_q4_k_q8_k(col_blocks, input);
}

/// Work function for Q5_K GEMV
/// Note: Uses simple vec_dot for per-row work stealing
/// For better decode performance, use K-extent GEMV directly
pub unsafe fn gemv_q5_k_work_fn(chunk: usize, _tid: usize, data: *const u8) {
    let work = &*(data as *const GemvQ5KWork);
    let weights = work.weights;
    let input = std::slice::from_raw_parts(work.input, work.nb);
    let output = std::slice::from_raw_parts_mut(work.output, work.out_features);
    let row_stride = work.row_stride;
    let nb = work.nb;

    let col_offset = chunk * row_stride;
    let col_blocks: &[crate::types::BlockQ5_K] = std::slice::from_raw_parts(
        weights.add(col_offset) as *const crate::types::BlockQ5_K,
        nb,
    );

    output[chunk] =
        crate::backend::arm::vec_dot::vec_dot_q5_k_q8_k(col_blocks, input);
}

/// Work function for Q6_K GEMV
pub unsafe fn gemv_q6_k_work_fn(chunk: usize, _tid: usize, data: *const u8) {
    let work = &*(data as *const GemvQ6KWork);
    let weights = work.weights;
    let input = std::slice::from_raw_parts(work.input, work.nb);
    let output = std::slice::from_raw_parts_mut(work.output, work.out_features);
    let row_stride = work.row_stride;
    let nb = work.nb;

    let col_offset = chunk * row_stride;
    let col_blocks: &[crate::types::BlockQ6_K] = std::slice::from_raw_parts(
        weights.add(col_offset) as *const crate::types::BlockQ6_K,
        nb,
    );

    output[chunk] =
        crate::backend::arm::vec_dot::vec_dot_q6_k_q8_k(col_blocks, input);
}

/// Decode layer graph executor
/// Executes all GEMV operations for a layer with barrier synchronization
pub struct DecodeLayerGraph {
    executor: GraphExecutor,
    /// Pre-allocated work structs for GEMV operations
    /// Q projection
    q_work: GemvQ4KWork,
    /// K projection
    k_work: GemvQ4KWork,
    /// V projection
    v_work: GemvQ4KWork,
    /// Output projection
    o_work: GemvQ4KWork,
    /// Gate projection
    gate_work: GemvQ4KWork,
    /// Up projection
    up_work: GemvQ4KWork,
    /// Down projection
    down_work: GemvQ4KWork,
}

impl DecodeLayerGraph {
    pub fn new(n_threads: usize) -> Self {
        Self {
            executor: GraphExecutor::new(n_threads),
            q_work: unsafe { std::mem::zeroed() },
            k_work: unsafe { std::mem::zeroed() },
            v_work: unsafe { std::mem::zeroed() },
            o_work: unsafe { std::mem::zeroed() },
            gate_work: unsafe { std::mem::zeroed() },
            up_work: unsafe { std::mem::zeroed() },
            down_work: unsafe { std::mem::zeroed() },
        }
    }

    /// Execute all GEMV operations for a layer with barrier synchronization
    /// This eliminates per-GEMV thread sync overhead
    ///
    /// # Safety
    /// All pointers must be valid for the duration of execution
    pub unsafe fn execute_q4_k(
        &mut self,
        weights_q: *const u8,
        weights_k: *const u8,
        weights_v: *const u8,
        weights_o: *const u8,
        weights_gate: *const u8,
        weights_up: *const u8,
        weights_down: *const u8,
        input: *const BlockQ8_K,
        output_q: *mut f32,
        output_k: *mut f32,
        output_v: *mut f32,
        attn_output: *const f32,
        output_o: *mut f32,
        output_gate: *mut f32,
        output_up: *mut f32,
        ffn_input: *const BlockQ8_K,
        output_down: *mut f32,
        out_features_q: usize,
        out_features_k: usize,
        out_features_v: usize,
        out_features_o: usize,
        out_features_gate: usize,
        out_features_up: usize,
        out_features_down: usize,
        row_stride: usize,
        nb: usize,
    ) {
        // Setup work structs
        self.q_work = GemvQ4KWork {
            weights: weights_q,
            input,
            output: output_q,
            out_features: out_features_q,
            row_stride,
            nb,
        };
        self.k_work = GemvQ4KWork {
            weights: weights_k,
            input,
            output: output_k,
            out_features: out_features_k,
            row_stride,
            nb,
        };
        self.v_work = GemvQ4KWork {
            weights: weights_v,
            input,
            output: output_v,
            out_features: out_features_v,
            row_stride,
            nb,
        };
        self.o_work = GemvQ4KWork {
            weights: weights_o,
            input: attn_output as *const BlockQ8_K, // Reinterpret as input
            output: output_o,
            out_features: out_features_o,
            row_stride,
            nb,
        };
        self.gate_work = GemvQ4KWork {
            weights: weights_gate,
            input: ffn_input,
            output: output_gate,
            out_features: out_features_gate,
            row_stride,
            nb,
        };
        self.up_work = GemvQ4KWork {
            weights: weights_up,
            input: ffn_input,
            output: output_up,
            out_features: out_features_up,
            row_stride,
            nb,
        };
        self.down_work = GemvQ4KWork {
            weights: weights_down,
            input: output_gate as *const BlockQ8_K, // After SiLU * up
            output: output_down,
            out_features: out_features_down,
            row_stride,
            nb,
        };

        // Build graph operations
        let ops = [
            GraphOp::new(
                out_features_q,
                gemv_q4_k_work_fn,
                &self.q_work as *const _ as *const u8,
            ),
            GraphOp::new(
                out_features_k,
                gemv_q4_k_work_fn,
                &self.k_work as *const _ as *const u8,
            ),
            GraphOp::new(
                out_features_v,
                gemv_q4_k_work_fn,
                &self.v_work as *const _ as *const u8,
            ),
            // Note: output projection requires attn_output which is computed after Q/K/V
            // We need to split the graph into two phases
        ];

        // Execute with barrier
        self.executor.execute(&ops);
    }

    pub fn num_threads(&self) -> usize {
        self.executor.num_threads()
    }
}

/// Simplified graph executor for single quantization type
/// Executes multiple GEMVs with work stealing and barrier sync
pub struct GemvGraph {
    executor: GraphExecutor,
}

impl GemvGraph {
    pub fn new(n_threads: usize) -> Self {
        Self { executor: GraphExecutor::new(n_threads) }
    }

    /// Execute multiple Q4_K GEMVs with barrier synchronization
    ///
    /// # Safety
    /// All pointers must be valid
    pub unsafe fn execute_q4_k(&self, gemvs: &[GemvQ4KWork]) {
        let ops: Vec<GraphOp> = gemvs
            .iter()
            .map(|work| {
                GraphOp::new(
                    work.out_features,
                    gemv_q4_k_work_fn,
                    work as *const _ as *const u8,
                )
            })
            .collect();

        self.executor.execute(&ops);
    }

    /// Execute multiple Q5_K GEMVs with barrier synchronization
    pub unsafe fn execute_q5_k(&self, gemvs: &[GemvQ5KWork]) {
        let ops: Vec<GraphOp> = gemvs
            .iter()
            .map(|work| {
                GraphOp::new(
                    work.out_features,
                    gemv_q5_k_work_fn,
                    work as *const _ as *const u8,
                )
            })
            .collect();

        self.executor.execute(&ops);
    }

    /// Execute multiple Q6_K GEMVs with barrier synchronization
    pub unsafe fn execute_q6_k(&self, gemvs: &[GemvQ6KWork]) {
        let ops: Vec<GraphOp> = gemvs
            .iter()
            .map(|work| {
                GraphOp::new(
                    work.out_features,
                    gemv_q6_k_work_fn,
                    work as *const _ as *const u8,
                )
            })
            .collect();

        self.executor.execute(&ops);
    }

    pub fn num_threads(&self) -> usize {
        self.executor.num_threads()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gemv_graph_basic() {
        let graph = GemvGraph::new(4);
        assert_eq!(graph.num_threads(), 4);
    }
}

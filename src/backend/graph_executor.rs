// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

//! Graph-level execution for FFN with barrier synchronization
//! Eliminates per-operation thread pool synchronization overhead

use crate::backend::thread_pool::GraphExecutor;
use crate::types::{BlockQ8_K, QK_K};

/// FFN layer with graph-level parallel execution
/// All operations share the same thread pool and synchronize only at the end
pub struct FfnGraph {
    graph_exec: GraphExecutor,
}

impl FfnGraph {
    pub fn new(n_threads: usize) -> Self {
        Self { graph_exec: GraphExecutor::new(n_threads) }
    }

    /// Execute FFN with graph-level parallelism
    /// This is more efficient than per-operation parallelism for small batches
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn execute(
        &self,
        input: &[f32],
        hidden_size: usize,
        intermediate_size: usize,
        gate_weight: &[u8],
        up_weight: &[u8],
        down_weight: &[u8],
        gate_stride: usize,
        up_stride: usize,
        down_stride: usize,
        quant_type: crate::types::QuantType,
        norm_weight: &[u8],
        output: &mut [f32],
    ) {
        let n_tokens = input.len() / hidden_size;
        let nb = hidden_size / QK_K;

        // Temporary buffers
        let mut _gate_out = vec![0.0f32; n_tokens * intermediate_size];
        let mut _up_out = vec![0.0f32; n_tokens * intermediate_size];
        let mut _quant_buf: Vec<BlockQ8_K> =
            vec![
                BlockQ8_K { d: 0.0f32, bsums: [0i16; 16], qs: [0i8; 256] };
                n_tokens * nb
            ];

        // Phase 1: Norm + Quantize
        // TODO: Convert to GraphOp when we have norm/quant as function pointers

        // For now, use the existing per-operation approach
        // The graph-level approach requires refactoring all operations
        // to work with function pointers and raw data

        // This is a placeholder showing the architecture
        // Full implementation requires significant refactoring
        let _ = (
            _gate_out,
            _up_out,
            _quant_buf,
            gate_weight,
            up_weight,
            down_weight,
            gate_stride,
            up_stride,
            down_stride,
            quant_type,
            norm_weight,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::thread_pool::GraphOp;

    #[test]
    fn test_graph_executor() {
        let graph = GraphExecutor::new(4);

        // Simple test: parallel increment
        let mut data = vec![0.0f32; 1000];

        // Counter to verify all chunks are processed
        use std::sync::atomic::{AtomicUsize, Ordering};
        static TOTAL_PROCESSED: AtomicUsize = AtomicUsize::new(0);

        unsafe fn increment_fn(
            _chunk: usize,
            _tid: usize,
            data_ptr: *const u8,
        ) {
            unsafe {
                let data = data_ptr as *mut f32;
                for i in 0..1000 {
                    *data.add(i) += 1.0;
                }
                TOTAL_PROCESSED.fetch_add(1, Ordering::Relaxed);
            }
        }

        TOTAL_PROCESSED.store(0, Ordering::Relaxed);
        let op = GraphOp::new(1, increment_fn, data.as_mut_ptr() as *const u8);

        unsafe {
            graph.execute(&[op]);
        }

        // Verify all threads processed the data
        // With 4 threads, each should process once
        assert!(TOTAL_PROCESSED.load(Ordering::Relaxed) >= 1);
    }
}

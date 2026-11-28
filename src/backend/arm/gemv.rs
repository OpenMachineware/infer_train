// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

// GEMV (single-token matrix-vector multiplication) for decode path
// with block-tiling for cache locality optimization

use crate::types::{
    BlockIQ4XS, BlockQ4_0, BlockQ4_K, BlockQ5_K, BlockQ6_K, BlockQ8_0,
    BlockQ8_K, QK_K,
};

use super::vec_dot::{
    vec_dot_iq4_xs_q8_k, vec_dot_q4_0_q8_0, vec_dot_q4_k_q8_k_raw,
    vec_dot_q5_k_q8_k_raw, vec_dot_q6_k_q8_k_raw,
};

pub const QK4_0: usize = 32;

// Block-tiling size from llama.cpp
// Use 64 for decode to reduce atomic operation overhead
// llama.cpp uses chunk_size=64 when nr1==1 (decode mode)
const BLOCK_ROWS: usize = 64;

// Work stealing threshold: use fixed distribution when n_chunks < n_threads * 4
// This matches llama.cpp's strategy in ggml-cpu.c:1468

// ============================================================================
// Vec dot wrappers for type erasure
// ============================================================================

unsafe fn vec_dot_iq4_xs_wrapper(
    row_ptr: *const u8,
    nb: usize,
    input_ptr: *const BlockQ8_K,
    _input_len: usize,
    out: *mut f32,
) {
    let row_blocks =
        std::slice::from_raw_parts(row_ptr as *const BlockIQ4XS, nb);
    let input = std::slice::from_raw_parts(input_ptr, nb);
    *out = vec_dot_iq4_xs_q8_k(row_blocks, input);
}

// ============================================================================
// Single-token GEMV (decode path)
// ============================================================================

/// GEMV for Q4_K with block-tiling
pub unsafe fn gemv_q4_k_transposed(
    weight_data: &[u8],
    weight_stride: usize,
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    max_threads: usize,
) {
    let nb = in_features / QK_K;
    let row_stride = if weight_stride > 0 {
        weight_stride
    } else {
        nb * std::mem::size_of::<BlockQ4_K>()
    };

    // Auto-compute thread allocation (llama.cpp style)
    // nr0 = out_features (output dimension)
    // nr1 = 1 (decode: single token)
    let (n_threads, chunk_size, _parallelize_rows) =
        crate::backend::thread_pool::gemv_thread_strategy(
            out_features,
            1,
            max_threads,
        );

    if n_threads <= 1 {
        // Single-thread path
        let weight_ptr = weight_data.as_ptr();
        let input_ptr = input.as_ptr() as *const u8;

        for block_start in (0..out_features).step_by(chunk_size) {
            let block_end = (block_start + chunk_size).min(out_features);

            for i in block_start..block_end {
                let row_ptr = weight_ptr.add(i * row_stride);

                // Prefetch next row to L1 cache
                if i + 8 < out_features {
                    #[cfg(target_arch = "aarch64")]
                    std::arch::asm!(
                        "prfm pldl1keep, [{0}]",
                        in(reg) weight_ptr.add((i + 8) * row_stride),
                        options(nomem, preserves_flags)
                    );
                }

                output[i] = vec_dot_q4_k_q8_k_raw(row_ptr, input_ptr, nb);
            }
        }
        return;
    }

    // Parallel processing using persistent thread pool with work stealing
    let n_chunks = (out_features + chunk_size - 1) / chunk_size;

    #[repr(C)]
    struct GemvWork {
        weight_ptr: *const u8,
        input_ptr: *const u8,
        output_ptr: *mut f32,
        out_features: usize,
        row_stride: usize,
        nb: usize,
        chunk_size: usize,
    }

    unsafe fn work_fn(chunk_idx: usize, _tid: usize, data: *const u8) {
        let work = &*(data as *const GemvWork);
        let block_start = chunk_idx * work.chunk_size;
        let block_end = (block_start + work.chunk_size).min(work.out_features);

        for i in block_start..block_end {
            let row_ptr = work.weight_ptr.add(i * work.row_stride);

            // Prefetch next row to L1 cache
            if i + 8 < work.out_features {
                #[cfg(target_arch = "aarch64")]
                std::arch::asm!(
                    "prfm pldl1keep, [{0}]",
                    in(reg) work.weight_ptr.add((i + 8) * work.row_stride),
                    options(nomem, preserves_flags)
                );
            }

            *work.output_ptr.add(i) =
                vec_dot_q4_k_q8_k_raw(row_ptr, work.input_ptr, work.nb);
        }
    }

    let work = GemvWork {
        weight_ptr: weight_data.as_ptr(),
        input_ptr: input.as_ptr() as *const u8,
        output_ptr: output.as_mut_ptr(),
        out_features,
        row_stride,
        nb,
        chunk_size,
    };

    crate::backend::thread_pool::parallel_stealing_raw(
        n_chunks,
        n_threads,
        work_fn,
        &work as *const _ as *const u8,
    );
}

/// GEMV for Q5_K with block-tiling
pub unsafe fn gemv_q5_k_transposed(
    weight_data: &[u8],
    weight_stride: usize,
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    max_threads: usize,
) {
    let nb = in_features / QK_K;
    let row_stride = if weight_stride > 0 {
        weight_stride
    } else {
        nb * std::mem::size_of::<BlockQ5_K>()
    };

    // Auto-compute thread allocation (llama.cpp style)
    let (n_threads, chunk_size, _) =
        crate::backend::thread_pool::gemv_thread_strategy(
            out_features,
            1,
            max_threads,
        );

    if n_threads <= 1 {
        let weight_ptr = weight_data.as_ptr();
        let input_ptr = input.as_ptr() as *const u8;

        for block_start in (0..out_features).step_by(chunk_size) {
            let block_end = (block_start + chunk_size).min(out_features);

            for i in block_start..block_end {
                let row_ptr = weight_ptr.add(i * row_stride);

                if i + 8 < out_features {
                    #[cfg(target_arch = "aarch64")]
                    std::arch::asm!(
                        "prfm pldl1keep, [{0}]",
                        in(reg) weight_ptr.add((i + 8) * row_stride),
                        options(nomem, preserves_flags)
                    );
                }

                output[i] = vec_dot_q5_k_q8_k_raw(row_ptr, input_ptr, nb);
            }
        }
        return;
    }

    let n_chunks = (out_features + chunk_size - 1) / chunk_size;

    #[repr(C)]
    struct GemvWork {
        weight_ptr: *const u8,
        input_ptr: *const u8,
        output_ptr: *mut f32,
        out_features: usize,
        row_stride: usize,
        nb: usize,
        chunk_size: usize,
    }

    unsafe fn work_fn(chunk_idx: usize, _tid: usize, data: *const u8) {
        let work = &*(data as *const GemvWork);
        let block_start = chunk_idx * work.chunk_size;
        let block_end = (block_start + work.chunk_size).min(work.out_features);

        for i in block_start..block_end {
            let row_ptr = work.weight_ptr.add(i * work.row_stride);

            if i + 8 < work.out_features {
                #[cfg(target_arch = "aarch64")]
                std::arch::asm!(
                    "prfm pldl1keep, [{0}]",
                    in(reg) work.weight_ptr.add((i + 8) * work.row_stride),
                    options(nomem, preserves_flags)
                );
            }

            *work.output_ptr.add(i) =
                vec_dot_q5_k_q8_k_raw(row_ptr, work.input_ptr, work.nb);
        }
    }

    let work = GemvWork {
        weight_ptr: weight_data.as_ptr(),
        input_ptr: input.as_ptr() as *const u8,
        output_ptr: output.as_mut_ptr(),
        out_features,
        row_stride,
        nb,
        chunk_size,
    };

    crate::backend::thread_pool::parallel_stealing_raw(
        n_chunks,
        n_threads,
        work_fn,
        &work as *const _ as *const u8,
    );
}

/// GEMV for Q6_K with block-tiling
pub unsafe fn gemv_q6_k_transposed(
    weight_data: &[u8],
    weight_stride: usize,
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    max_threads: usize,
) {
    let nb = in_features / QK_K;
    let row_stride = if weight_stride > 0 {
        weight_stride
    } else {
        nb * std::mem::size_of::<BlockQ6_K>()
    };

    // Auto-compute thread allocation (llama.cpp style)
    let (n_threads, chunk_size, _) =
        crate::backend::thread_pool::gemv_thread_strategy(
            out_features,
            1,
            max_threads,
        );

    if n_threads <= 1 {
        let weight_ptr = weight_data.as_ptr();
        let input_ptr = input.as_ptr() as *const u8;

        for block_start in (0..out_features).step_by(chunk_size) {
            let block_end = (block_start + chunk_size).min(out_features);

            for i in block_start..block_end {
                let row_ptr = weight_ptr.add(i * row_stride);

                if i + 8 < out_features {
                    #[cfg(target_arch = "aarch64")]
                    std::arch::asm!(
                        "prfm pldl1keep, [{0}]",
                        in(reg) weight_ptr.add((i + 8) * row_stride),
                        options(nomem, preserves_flags)
                    );
                }

                output[i] = vec_dot_q6_k_q8_k_raw(row_ptr, input_ptr, nb);
            }
        }
        return;
    }

    let n_chunks = (out_features + chunk_size - 1) / chunk_size;

    #[repr(C)]
    struct GemvWork {
        weight_ptr: *const u8,
        input_ptr: *const u8,
        output_ptr: *mut f32,
        out_features: usize,
        row_stride: usize,
        nb: usize,
        chunk_size: usize,
    }

    unsafe fn work_fn(chunk_idx: usize, _tid: usize, data: *const u8) {
        let work = &*(data as *const GemvWork);
        let block_start = chunk_idx * work.chunk_size;
        let block_end = (block_start + work.chunk_size).min(work.out_features);

        for i in block_start..block_end {
            let row_ptr = work.weight_ptr.add(i * work.row_stride);

            if i + 8 < work.out_features {
                #[cfg(target_arch = "aarch64")]
                std::arch::asm!(
                    "prfm pldl1keep, [{0}]",
                    in(reg) work.weight_ptr.add((i + 8) * work.row_stride),
                    options(nomem, preserves_flags)
                );
            }

            *work.output_ptr.add(i) =
                vec_dot_q6_k_q8_k_raw(row_ptr, work.input_ptr, work.nb);
        }
    }

    let work = GemvWork {
        weight_ptr: weight_data.as_ptr(),
        input_ptr: input.as_ptr() as *const u8,
        output_ptr: output.as_mut_ptr(),
        out_features,
        row_stride,
        nb,
        chunk_size,
    };

    crate::backend::thread_pool::parallel_stealing_raw(
        n_chunks,
        n_threads,
        work_fn,
        &work as *const _ as *const u8,
    );
}

/// GEMV for IQ4_XS with block-tiling
pub unsafe fn gemv_iq4_xs_transposed(
    weight_data: &[u8],
    weight_stride: usize,
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    max_threads: usize,
) {
    let nb = in_features / QK_K;
    let row_stride = if weight_stride > 0 {
        weight_stride
    } else {
        nb * std::mem::size_of::<BlockIQ4XS>()
    };

    // Auto-compute thread allocation (llama.cpp style)
    let (n_threads, chunk_size, _) =
        crate::backend::thread_pool::gemv_thread_strategy(
            out_features,
            1,
            max_threads,
        );

    if n_threads <= 1 {
        for block_start in (0..out_features).step_by(chunk_size) {
            let block_end = (block_start + chunk_size).min(out_features);

            for i in block_start..block_end {
                let row_ptr = weight_data.as_ptr().add(i * row_stride);
                (vec_dot_iq4_xs_wrapper)(
                    row_ptr,
                    nb,
                    input.as_ptr(),
                    input.len(),
                    &mut output[i],
                );
            }
        }
        return;
    }

    let n_chunks = (out_features + chunk_size - 1) / chunk_size;

    #[repr(C)]
    struct GemvWork {
        weight_ptr: *const u8,
        input_ptr: *const BlockQ8_K,
        input_len: usize,
        output_ptr: *mut f32,
        out_features: usize,
        row_stride: usize,
        nb: usize,
        chunk_size: usize,
    }

    unsafe fn work_fn(chunk_idx: usize, _tid: usize, data: *const u8) {
        let work = &*(data as *const GemvWork);
        let block_start = chunk_idx * work.chunk_size;
        let block_end = (block_start + work.chunk_size).min(work.out_features);

        for i in block_start..block_end {
            let row_ptr = work.weight_ptr.add(i * work.row_stride);
            (vec_dot_iq4_xs_wrapper)(
                row_ptr,
                work.nb,
                work.input_ptr,
                work.input_len,
                work.output_ptr.add(i),
            );
        }
    }

    let work = GemvWork {
        weight_ptr: weight_data.as_ptr(),
        input_ptr: input.as_ptr(),
        input_len: input.len(),
        output_ptr: output.as_mut_ptr(),
        out_features,
        row_stride,
        nb,
        chunk_size,
    };

    crate::backend::thread_pool::parallel_stealing_raw(
        n_chunks,
        n_threads,
        work_fn,
        &work as *const _ as *const u8,
    );
}

/// GEMV for Q4_0
pub unsafe fn gemv_q4_0_transposed(
    weight_data: &[u8],
    weight_stride: usize,
    input: &[BlockQ8_0],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    _max_threads: usize,
) {
    let nb = in_features / QK4_0;

    // Q4_0 is rarely used for large layers, single-thread is sufficient
    for i in 0..out_features {
        let col_offset = i * weight_stride;
        let col_blocks: &[BlockQ4_0] = std::slice::from_raw_parts(
            weight_data.as_ptr().add(col_offset) as *const BlockQ4_0,
            nb,
        );
        output[i] = vec_dot_q4_0_q8_0(col_blocks, input);
    }
}

// ============================================================================
// Batch GEMV with single synchronization (like llama.cpp graph execution)
// ============================================================================

/// Vec dot function type
type VecDotFn = unsafe fn(*const u8, *const u8, usize) -> f32;

/// Get vec_dot function for quantization type
fn get_vec_dot_fn(quant_type: crate::types::QuantType) -> Option<VecDotFn> {
    match quant_type {
        crate::types::QuantType::Q4_K => Some(vec_dot_q4_k_q8_k_raw),
        crate::types::QuantType::Q5_K => Some(vec_dot_q5_k_q8_k_raw),
        crate::types::QuantType::Q6_K => Some(vec_dot_q6_k_q8_k_raw),
        _ => None,
    }
}

/// Single GEMV operation for batch execution with mixed quantization support
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GemvOp {
    pub weights: *const u8,
    pub input: *const u8,
    pub output: *mut f32,
    pub out_features: usize,
    pub row_stride: usize,
    pub nb: usize,
    /// Quantization type for this weight (enables mixed-type batch execution)
    pub quant_type: crate::types::QuantType,
    /// Pre-computed vec_dot function pointer for this op
    pub vec_dot_fn: VecDotFn,
}

impl GemvOp {
    /// Create a new GemvOp with automatic function pointer setup
    pub fn new(
        weights: *const u8,
        input: *const u8,
        output: *mut f32,
        out_features: usize,
        row_stride: usize,
        nb: usize,
        quant_type: crate::types::QuantType,
    ) -> Option<Self> {
        let vec_dot_fn = get_vec_dot_fn(quant_type)?;
        Some(Self {
            weights,
            input,
            output,
            out_features,
            row_stride,
            nb,
            quant_type,
            vec_dot_fn,
        })
    }
}

/// Execute multiple GEMV operations with single synchronization
/// Supports mixed quantization types (like llama.cpp type_traits_cpu dispatch)
pub unsafe fn gemv_batch(ops: &[GemvOp], max_threads: usize) {
    if ops.is_empty() {
        return;
    }

    // Calculate total chunks across all GEMVs
    let chunk_size = 64;
    let total_chunks: usize = ops
        .iter()
        .map(|op| (op.out_features + chunk_size - 1) / chunk_size)
        .sum();

    // Limit threads
    let force_single = std::env::var("GEMV_FORCE_SINGLE").is_ok();
    let n_threads =
        if force_single { 1 } else { max_threads.min(4).min(total_chunks) };

    if n_threads <= 1 {
        // Single-thread: execute each GEMV sequentially
        for op in ops {
            let vec_dot = op.vec_dot_fn;
            for i in 0..op.out_features {
                let row_ptr = op.weights.add(i * op.row_stride);
                *op.output.add(i) = vec_dot(row_ptr, op.input, op.nb);
            }
        }
        return;
    }

    // Multi-threaded batch execution with work stealing
    #[repr(C)]
    struct BatchWork {
        ops_ptr: *const GemvOp,
        n_ops: usize,
        chunk_size: usize,
        chunks_per_op: *const usize,
    }

    unsafe fn batch_work_fn(global_chunk: usize, _tid: usize, data: *const u8) {
        let work = &*(data as *const BatchWork);
        let chunk_size = work.chunk_size;
        let chunks_per_op =
            std::slice::from_raw_parts(work.chunks_per_op, work.n_ops);

        let mut op_idx = work.n_ops - 1;
        let mut chunks_before = 0;
        for (i, &n_chunks) in chunks_per_op.iter().enumerate() {
            if global_chunk < chunks_before + n_chunks {
                op_idx = i;
                break;
            }
            chunks_before += n_chunks;
        }

        let ops = std::slice::from_raw_parts(work.ops_ptr, work.n_ops);
        let op = &ops[op_idx];
        let local_chunk = global_chunk - chunks_before;

        let row_start = local_chunk * chunk_size;
        let row_end = (row_start + chunk_size).min(op.out_features);

        let vec_dot = op.vec_dot_fn;
        for i in row_start..row_end {
            let row_ptr = op.weights.add(i * op.row_stride);
            *op.output.add(i) = vec_dot(row_ptr, op.input, op.nb);
        }
    }

    let chunks_per_op: Vec<usize> = ops
        .iter()
        .map(|op| (op.out_features + chunk_size - 1) / chunk_size)
        .collect();

    let work = BatchWork {
        ops_ptr: ops.as_ptr(),
        n_ops: ops.len(),
        chunk_size,
        chunks_per_op: chunks_per_op.as_ptr(),
    };

    crate::backend::thread_pool::parallel_stealing_raw(
        total_chunks,
        n_threads,
        batch_work_fn,
        &work as *const _ as *const u8,
    );
}

// Legacy functions for backward compatibility
/// Execute multiple GEMV operations for Q5_K with single synchronization
pub unsafe fn gemv_batch_q5_k(ops: &[GemvOp], max_threads: usize) {
    gemv_batch(ops, max_threads);
}

/// Execute multiple GEMV operations for Q4_K with single synchronization (legacy)
pub unsafe fn gemv_batch_q4_k(ops: &[GemvOp], max_threads: usize) {
    gemv_batch(ops, max_threads);
}

/// Execute multiple GEMV operations for Q6_K with single synchronization (legacy)
pub unsafe fn gemv_batch_q6_k(ops: &[GemvOp], max_threads: usize) {
    gemv_batch(ops, max_threads);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gemv_op_creation() {
        let op = GemvOp::new(
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            0,
            0,
            crate::types::QuantType::Q5_K,
        );
        assert!(op.is_some());
    }
}

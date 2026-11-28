// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

// GEMV with block-tiling for cache locality optimization
// Based on llama.cpp's ggml-cpu.c block-tiling approach

use crate::types::{
    BlockIQ4XS, BlockQ4_0, BlockQ4_K, BlockQ5_K, BlockQ6_K, BlockQ8_0,
    BlockQ8_K, QK_K,
};

use super::vec_dot::{
    vec_dot_iq4_xs_q8_k, vec_dot_q4_0_q8_0, vec_dot_q4_k_q8_k,
    vec_dot_q4_k_q8_k_2rows_1input, vec_dot_q4_k_q8_k_raw, vec_dot_q5_k_q8_k,
    vec_dot_q5_k_q8_k_raw, vec_dot_q6_k_q8_k, vec_dot_q6_k_q8_k_2rows_1input,
    vec_dot_q6_k_q8_k_raw,
};
use crate::backend::thread_pool::parallel_stealing_raw;

pub const QK4_0: usize = 32;

// Block-tiling size from llama.cpp
// Use 64 for decode to reduce atomic operation overhead
// llama.cpp uses chunk_size=64 when nr1==1 (decode mode)
const BLOCK_ROWS: usize = 64;

// Block-tiling for prefill: 16 tokens × 16 rows
// Weight is reused 16 times in L1 cache
const BLK_0: usize = 16; // rows per block
const BLK_1: usize = 16; // tokens per block

// Tiled GEMM constants from llama.cpp
const TILED_TILE_K: usize = 256; // one QK_K block
const TILED_MICRO: usize = 16; // microtile edge

/// Calculate k_extent for narrow path GEMM based on L1 cache
/// This determines how many K elements to process contiguously for better memory bandwidth
/// when batch size is small (memory-bound case)
fn tiled_narrow_k_extent(n_rows: usize, ne00: usize) -> usize {
    let l1 = 31 * 1024; // fit weights in 31KB to leave room for scales

    let rows = if n_rows < TILED_MICRO { TILED_MICRO } else { n_rows };
    let mut ke = l1 / (TILED_MICRO + rows);
    ke &= !(TILED_TILE_K - 1); // floor to a multiple of 256

    // buffer ceiling: 256 * 256 / 16 = 4096
    let ke_max = 256 * TILED_TILE_K / TILED_MICRO;
    if ke > ke_max {
        ke = ke_max;
    }

    // Find a k_extent that divides ne00 evenly
    while ke >= TILED_TILE_K && ne00 % ke != 0 {
        ke -= TILED_TILE_K;
    }

    if ke < TILED_TILE_K { 0 } else { ke }
}

// ============================================================================
// Work data structures for thread pool
// ============================================================================

#[repr(C)]
struct GemvWorkData {
    weight_ptr: *const u8,
    row_stride: usize,
    input_ptr: *const BlockQ8_K,
    input_len: usize,
    output_ptr: *mut f32,
    out_features: usize,
    nb: usize,
    n_threads: usize, // Number of threads for row-based distribution
    vec_dot_fn: unsafe fn(*const u8, usize, *const BlockQ8_K, usize, *mut f32),
}

/// Work function for row-based parallelism (llama.cpp style)
/// Each thread processes a range of rows
/// The n_chunks is set to n_threads, so chunk_idx == tid
unsafe fn gemv_work_fn_rows(chunk_idx: usize, _tid: usize, data: *const u8) {
    let work = &*(data as *const GemvWorkData);

    // Calculate rows per thread
    let rows_per_thread =
        (work.out_features + work.n_threads - 1) / work.n_threads;
    let row_start = chunk_idx * rows_per_thread;
    let row_end = (row_start + rows_per_thread).min(work.out_features);

    if row_start >= work.out_features {
        return;
    }

    let input_slice =
        std::slice::from_raw_parts(work.input_ptr, work.input_len);

    // Process rows in blocks for cache efficiency
    for block_start in (row_start..row_end).step_by(BLOCK_ROWS) {
        let block_end = (block_start + BLOCK_ROWS).min(row_end);
        let mut tmp = [0.0f32; BLOCK_ROWS];

        for i in block_start..block_end {
            (work.vec_dot_fn)(
                work.weight_ptr.add(i * work.row_stride),
                work.nb,
                input_slice.as_ptr(),
                input_slice.len(),
                &mut tmp[i - block_start],
            );
        }

        for i in block_start..block_end {
            *work.output_ptr.add(i) = tmp[i - block_start];
        }
    }
}

/// Generic work function for GEMV block processing
unsafe fn gemv_work_fn(block_idx: usize, _tid: usize, data: *const u8) {
    let work = &*(data as *const GemvWorkData);
    let row_start = block_idx * BLOCK_ROWS;
    let row_end = (row_start + BLOCK_ROWS).min(work.out_features);

    let input_slice =
        std::slice::from_raw_parts(work.input_ptr, work.input_len);
    let mut tmp = [0.0f32; BLOCK_ROWS];

    for i in row_start..row_end {
        (work.vec_dot_fn)(
            work.weight_ptr.add(i * work.row_stride),
            work.nb,
            input_slice.as_ptr(),
            input_slice.len(),
            &mut tmp[i - row_start],
        );
    }

    for i in row_start..row_end {
        *work.output_ptr.add(i) = tmp[i - row_start];
    }
}

// ============================================================================
// Vec dot wrappers for type erasure
// ============================================================================

unsafe fn vec_dot_q4_k_wrapper(
    row_ptr: *const u8,
    nb: usize,
    input_ptr: *const BlockQ8_K,
    _input_len: usize,
    out: *mut f32,
) {
    // Use raw pointer interface to avoid slice creation overhead
    *out = vec_dot_q4_k_q8_k_raw(row_ptr, input_ptr as *const u8, nb);
}

unsafe fn vec_dot_q5_k_wrapper(
    row_ptr: *const u8,
    nb: usize,
    input_ptr: *const BlockQ8_K,
    _input_len: usize,
    out: *mut f32,
) {
    // Use raw pointer interface to avoid slice creation overhead
    *out = vec_dot_q5_k_q8_k_raw(row_ptr, input_ptr as *const u8, nb);
}

unsafe fn vec_dot_q6_k_wrapper(
    row_ptr: *const u8,
    nb: usize,
    input_ptr: *const BlockQ8_K,
    _input_len: usize,
    out: *mut f32,
) {
    // Use raw pointer interface to avoid slice creation overhead
    *out = vec_dot_q6_k_q8_k_raw(row_ptr, input_ptr as *const u8, nb);
}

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
// Single-token GEMV (decode path) - using thread pool
// ============================================================================

/// GEMV for Q4_K with block-tiling using persistent thread pool
pub unsafe fn gemv_q4_k_transposed(
    weight_data: &[u8],
    weight_stride: usize,
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_threads: usize,
) {
    let nb = in_features / QK_K;
    let row_stride = if weight_stride > 0 {
        weight_stride
    } else {
        nb * std::mem::size_of::<BlockQ4_K>()
    };

    // Only use parallelism for large GEMVs (>= 2048 output features)
    let use_parallel = n_threads > 1 && out_features >= 2048;

    if !use_parallel {
        // Optimized sequential processing with prefetch
        let weight_ptr = weight_data.as_ptr();
        let input_ptr = input.as_ptr() as *const u8;

        for block_start in (0..out_features).step_by(BLOCK_ROWS) {
            let block_end = (block_start + BLOCK_ROWS).min(out_features);
            let mut tmp = [0.0f32; BLOCK_ROWS];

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

                tmp[i - block_start] =
                    vec_dot_q4_k_q8_k_raw(row_ptr, input_ptr, nb);
            }

            for i in block_start..block_end {
                output[i] = tmp[i - block_start];
            }
        }
        return;
    }

    // Parallel processing for large GEMVs
    let rows_per_thread = (out_features + n_threads - 1) / n_threads;
    let weight_ptr = weight_data.as_ptr() as usize;
    let input_ptr = input.as_ptr() as usize;
    let output_ptr = output.as_mut_ptr() as usize;

    std::thread::scope(|s| {
        for tid in 0..n_threads {
            let row_start = tid * rows_per_thread;
            let row_end = (row_start + rows_per_thread).min(out_features);

            if row_start >= out_features {
                continue;
            }

            s.spawn(move || {
                let input_raw = input_ptr as *const u8;
                let weight_base = weight_ptr as *const u8;
                let out_base = output_ptr as *mut f32;

                for block_start in (row_start..row_end).step_by(BLOCK_ROWS) {
                    let block_end = (block_start + BLOCK_ROWS).min(row_end);
                    let mut tmp = [0.0f32; BLOCK_ROWS];

                    for i in block_start..block_end {
                        let row_ptr = weight_base.add(i * row_stride);

                        // Prefetch next row to L1 cache
                        if i + 8 < out_features {
                            #[cfg(target_arch = "aarch64")]
                            std::arch::asm!(
                                "prfm pldl1keep, [{0}]",
                                in(reg) weight_base.add((i + 8) * row_stride),
                                options(nomem, preserves_flags)
                            );
                        }

                        tmp[i - block_start] =
                            vec_dot_q4_k_q8_k_raw(row_ptr, input_raw, nb);
                    }

                    for i in block_start..block_end {
                        *out_base.add(i) = tmp[i - block_start];
                    }
                }
            });
        }
    });
}

/// GEMV for Q5_K with block-tiling using persistent thread pool
pub unsafe fn gemv_q5_k_transposed(
    weight_data: &[u8],
    weight_stride: usize,
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_threads: usize,
) {
    let nb = in_features / QK_K;
    let row_stride = if weight_stride > 0 {
        weight_stride
    } else {
        nb * std::mem::size_of::<BlockQ5_K>()
    };

    // Only use parallelism for large GEMVs (>= 2048 output features)
    // Small GEMVs are memory-bound and thread creation overhead dominates
    let use_parallel = n_threads > 1 && out_features >= 2048;

    if !use_parallel {
        // Optimized sequential processing with prefetch
        // Use raw pointer interface directly, no function call overhead
        let weight_ptr = weight_data.as_ptr();
        let input_ptr = input.as_ptr() as *const u8;

        // Process rows in blocks for cache efficiency
        for block_start in (0..out_features).step_by(BLOCK_ROWS) {
            let block_end = (block_start + BLOCK_ROWS).min(out_features);
            let mut tmp = [0.0f32; BLOCK_ROWS];

            for i in block_start..block_end {
                let row_ptr = weight_ptr.add(i * row_stride);

                // Prefetch next row to L1 cache (8 rows ahead)
                if i + 8 < out_features {
                    #[cfg(target_arch = "aarch64")]
                    std::arch::asm!(
                        "prfm pldl1keep, [{0}]",
                        in(reg) weight_ptr.add((i + 8) * row_stride),
                        options(nomem, preserves_flags)
                    );
                }

                tmp[i - block_start] =
                    vec_dot_q5_k_q8_k_raw(row_ptr, input_ptr, nb);
            }

            // Batch write output to reduce store pressure
            for i in block_start..block_end {
                output[i] = tmp[i - block_start];
            }
        }
        return;
    }

    // Parallel processing for large GEMVs
    let rows_per_thread = (out_features + n_threads - 1) / n_threads;
    let weight_ptr = weight_data.as_ptr() as usize;
    let input_ptr = input.as_ptr() as usize;
    let output_ptr = output.as_mut_ptr() as usize;

    std::thread::scope(|s| {
        for tid in 0..n_threads {
            let row_start = tid * rows_per_thread;
            let row_end = (row_start + rows_per_thread).min(out_features);

            if row_start >= out_features {
                continue;
            }

            s.spawn(move || {
                let input_raw = input_ptr as *const u8;
                let weight_base = weight_ptr as *const u8;
                let out_base = output_ptr as *mut f32;

                for block_start in (row_start..row_end).step_by(BLOCK_ROWS) {
                    let block_end = (block_start + BLOCK_ROWS).min(row_end);
                    let mut tmp = [0.0f32; BLOCK_ROWS];

                    for i in block_start..block_end {
                        let row_ptr = weight_base.add(i * row_stride);

                        // Prefetch next row to L1 cache
                        if i + 8 < out_features {
                            #[cfg(target_arch = "aarch64")]
                            std::arch::asm!(
                                "prfm pldl1keep, [{0}]",
                                in(reg) weight_base.add((i + 8) * row_stride),
                                options(nomem, preserves_flags)
                            );
                        }

                        tmp[i - block_start] =
                            vec_dot_q5_k_q8_k_raw(row_ptr, input_raw, nb);
                    }

                    for i in block_start..block_end {
                        *out_base.add(i) = tmp[i - block_start];
                    }
                }
            });
        }
    });
}

/// GEMV for Q6_K with block-tiling using persistent thread pool
pub unsafe fn gemv_q6_k_transposed(
    weight_data: &[u8],
    weight_stride: usize,
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_threads: usize,
) {
    let nb = in_features / QK_K;
    let row_stride = if weight_stride > 0 {
        weight_stride
    } else {
        nb * std::mem::size_of::<BlockQ6_K>()
    };

    // Only use parallelism for large GEMVs (>= 2048 output features)
    let use_parallel = n_threads > 1 && out_features >= 2048;

    if !use_parallel {
        // Optimized sequential processing with prefetch
        let weight_ptr = weight_data.as_ptr();
        let input_ptr = input.as_ptr() as *const u8;

        for block_start in (0..out_features).step_by(BLOCK_ROWS) {
            let block_end = (block_start + BLOCK_ROWS).min(out_features);
            let mut tmp = [0.0f32; BLOCK_ROWS];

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

                tmp[i - block_start] =
                    vec_dot_q6_k_q8_k_raw(row_ptr, input_ptr, nb);
            }

            for i in block_start..block_end {
                output[i] = tmp[i - block_start];
            }
        }
        return;
    }

    // Parallel processing for large GEMVs
    let rows_per_thread = (out_features + n_threads - 1) / n_threads;
    let weight_ptr = weight_data.as_ptr() as usize;
    let input_ptr = input.as_ptr() as usize;
    let output_ptr = output.as_mut_ptr() as usize;

    std::thread::scope(|s| {
        for tid in 0..n_threads {
            let row_start = tid * rows_per_thread;
            let row_end = (row_start + rows_per_thread).min(out_features);

            if row_start >= out_features {
                continue;
            }

            s.spawn(move || {
                let input_raw = input_ptr as *const u8;
                let weight_base = weight_ptr as *const u8;
                let out_base = output_ptr as *mut f32;

                for block_start in (row_start..row_end).step_by(BLOCK_ROWS) {
                    let block_end = (block_start + BLOCK_ROWS).min(row_end);
                    let mut tmp = [0.0f32; BLOCK_ROWS];

                    for i in block_start..block_end {
                        let row_ptr = weight_base.add(i * row_stride);

                        // Prefetch next row to L1 cache
                        if i + 8 < out_features {
                            #[cfg(target_arch = "aarch64")]
                            std::arch::asm!(
                                "prfm pldl1keep, [{0}]",
                                in(reg) weight_base.add((i + 8) * row_stride),
                                options(nomem, preserves_flags)
                            );
                        }

                        tmp[i - block_start] =
                            vec_dot_q6_k_q8_k_raw(row_ptr, input_raw, nb);
                    }

                    for i in block_start..block_end {
                        *out_base.add(i) = tmp[i - block_start];
                    }
                }
            });
        }
    });
}

/// GEMV for IQ4_XS with block-tiling using persistent thread pool
pub unsafe fn gemv_iq4_xs_transposed(
    weight_data: &[u8],
    weight_stride: usize,
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_threads: usize,
) {
    let nb = in_features / QK_K;
    let row_stride = if weight_stride > 0 {
        weight_stride
    } else {
        nb * std::mem::size_of::<BlockIQ4XS>()
    };

    gemv_with_pool(
        weight_data,
        row_stride,
        input,
        output,
        out_features,
        nb,
        n_threads,
        vec_dot_iq4_xs_wrapper,
    );
}

/// Generic GEMV - only parallelize for large outputs
#[inline(always)]
unsafe fn gemv_with_pool(
    weight_data: &[u8],
    row_stride: usize,
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    nb: usize,
    n_threads: usize,
    vec_dot_fn: unsafe fn(*const u8, usize, *const BlockQ8_K, usize, *mut f32),
) {
    // Only use parallelism for large GEMVs (>= 2048 output features)
    // Small GEMVs are memory-bound and thread creation overhead dominates
    let use_parallel = n_threads > 1 && out_features >= 2048;

    if !use_parallel {
        // Sequential processing
        for block_start in (0..out_features).step_by(BLOCK_ROWS) {
            let block_end = (block_start + BLOCK_ROWS).min(out_features);
            let mut tmp = [0.0f32; BLOCK_ROWS];

            for i in block_start..block_end {
                let row_ptr = weight_data.as_ptr().add(i * row_stride);
                (vec_dot_fn)(
                    row_ptr,
                    nb,
                    input.as_ptr(),
                    input.len(),
                    &mut tmp[i - block_start],
                );
            }

            for i in block_start..block_end {
                output[i] = tmp[i - block_start];
            }
        }
        return;
    }

    // Parallel processing for large GEMVs
    let rows_per_thread = (out_features + n_threads - 1) / n_threads;
    let weight_ptr = weight_data.as_ptr() as usize;
    let input_ptr = input.as_ptr() as usize;
    let input_len = input.len();
    let output_ptr = output.as_mut_ptr() as usize;

    std::thread::scope(|s| {
        for tid in 0..n_threads {
            let row_start = tid * rows_per_thread;
            let row_end = (row_start + rows_per_thread).min(out_features);

            if row_start >= out_features {
                continue;
            }

            s.spawn(move || {
                let input_slice = std::slice::from_raw_parts(
                    input_ptr as *const BlockQ8_K,
                    input_len,
                );
                let weight_base = weight_ptr as *const u8;
                let out_base = output_ptr as *mut f32;

                for block_start in (row_start..row_end).step_by(BLOCK_ROWS) {
                    let block_end = (block_start + BLOCK_ROWS).min(row_end);
                    let mut tmp = [0.0f32; BLOCK_ROWS];

                    for i in block_start..block_end {
                        (vec_dot_fn)(
                            weight_base.add(i * row_stride),
                            nb,
                            input_slice.as_ptr(),
                            input_slice.len(),
                            &mut tmp[i - block_start],
                        );
                    }

                    for i in block_start..block_end {
                        *out_base.add(i) = tmp[i - block_start];
                    }
                }
            });
        }
    });
}

/// GEMV for Q4_0
pub unsafe fn gemv_q4_0_transposed(
    weight_data: &[u8],
    weight_stride: usize,
    input: &[BlockQ8_0],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    _n_threads: usize,
) {
    let nb = in_features / QK4_0;

    for block_start in (0..out_features).step_by(BLOCK_ROWS) {
        let block_end = (block_start + BLOCK_ROWS).min(out_features);
        for i in block_start..block_end {
            let col_offset = i * weight_stride;
            let col_blocks: &[BlockQ4_0] = std::slice::from_raw_parts(
                weight_data.as_ptr().add(col_offset) as *const BlockQ4_0,
                nb,
            );
            output[i] = vec_dot_q4_0_q8_0(col_blocks, input);
        }
    }
}

// ============================================================================
// Batch GEMV (prefill path)
// ============================================================================

/// Batched GEMV for Q4_K with three-path GEMM optimization:
/// - batch <= 16 (narrow path): weight-centric, memory-bound case
///   Process weights row by row, reusing each weight row across all tokens
/// - batch > 16 (standard path): block-tiling for L1 cache reuse
pub fn mul_mat_q4_k(
    weight_data: &[u8],
    weight_stride: usize,
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_tokens: usize,
    n_threads: usize,
) -> Result<(), String> {
    if n_threads <= 1 {
        return Err(format!(
            "GEMM requires n_threads > 1, got n_threads={}. For single-token inference, use gemv_q4_k_transposed.",
            n_threads
        ));
    }

    let nb = in_features / QK_K;
    let row_stride = if weight_stride > 0 {
        weight_stride
    } else {
        nb * std::mem::size_of::<BlockQ4_K>()
    };

    if n_tokens <= TILED_MICRO {
        // Narrow path (batch <= 16): memory-bound case
        // Process weights row by row, reusing each weight row across all tokens
        // This is optimal for memory bandwidth as each weight row is read once
        #[repr(C)]
        struct NarrowWork {
            output_ptr: usize,
            weight_ptr: usize,
            input_ptr: usize,
            out_features: usize,
            n_tokens: usize,
            nb: usize,
            row_stride: usize,
        }

        let work = NarrowWork {
            output_ptr: output.as_mut_ptr() as usize,
            weight_ptr: weight_data.as_ptr() as usize,
            input_ptr: input.as_ptr() as usize,
            out_features,
            n_tokens,
            nb,
            row_stride,
        };

        unsafe fn narrow_work_fn(row_idx: usize, _tid: usize, data: *const u8) {
            let work = &*(data as *const NarrowWork);
            let output_ptr = work.output_ptr as *mut f32;
            let weight_ptr = work.weight_ptr as *const u8;
            let input_ptr = work.input_ptr as *const BlockQ8_K;

            let row_blocks: &[BlockQ4_K] = std::slice::from_raw_parts(
                weight_ptr.add(row_idx * work.row_stride) as *const BlockQ4_K,
                work.nb,
            );

            for t in 0..work.n_tokens {
                let input_slice = std::slice::from_raw_parts(
                    input_ptr.add(t * work.nb),
                    work.nb,
                );
                let result = vec_dot_q4_k_q8_k(row_blocks, input_slice);
                *output_ptr.add(t * work.out_features + row_idx) = result;
            }
        }

        unsafe {
            crate::backend::thread_pool::parallel_stealing_raw(
                out_features,
                n_threads,
                narrow_work_fn,
                &work as *const _ as *const u8,
            );
        }
    } else {
        // Standard path (batch > 16): parallel block-tiling
        // 16 tokens × 16 rows, weight reused in L1 cache
        let n_blk0 = (out_features + BLK_0 - 1) / BLK_0;
        let n_blk1 = (n_tokens + BLK_1 - 1) / BLK_1;
        let total_blocks = n_blk0 * n_blk1;

        #[repr(C)]
        struct BlockWork {
            output_ptr: usize,
            weight_ptr: usize,
            input_ptr: usize,
            out_features: usize,
            n_tokens: usize,
            nb: usize,
            row_stride: usize,
            n_blk1: usize,
        }

        let work = BlockWork {
            output_ptr: output.as_mut_ptr() as usize,
            weight_ptr: weight_data.as_ptr() as usize,
            input_ptr: input.as_ptr() as usize,
            out_features,
            n_tokens,
            nb,
            row_stride,
            n_blk1,
        };

        unsafe fn block_work_fn(blk_idx: usize, _tid: usize, data: *const u8) {
            let work = &*(data as *const BlockWork);
            let output_ptr = work.output_ptr as *mut f32;
            let weight_ptr = work.weight_ptr as *const u8;
            let input_ptr = work.input_ptr as *const BlockQ8_K;

            let blk0 = blk_idx / work.n_blk1;
            let blk1 = blk_idx % work.n_blk1;

            let row_start = blk0 * BLK_0;
            let row_end = (row_start + BLK_0).min(work.out_features);
            let token_start = blk1 * BLK_1;
            let token_end = (token_start + BLK_1).min(work.n_tokens);
            let n_tokens_in_block = token_end - token_start;

            // Precompute input pointers for all tokens in this block
            let mut input_ptrs: [*const BlockQ8_K; BLK_1] =
                [std::ptr::null(); BLK_1];
            for t in 0..n_tokens_in_block {
                input_ptrs[t] = input_ptr.add((token_start + t) * work.nb);
            }

            // Process two rows at a time using MMLA for better memory bandwidth
            // Fallback to single-row for the last row if odd number
            let mut i_row = row_start;
            while i_row + 1 < row_end {
                let row0_blocks: &[BlockQ4_K] = std::slice::from_raw_parts(
                    weight_ptr.add(i_row * work.row_stride) as *const BlockQ4_K,
                    work.nb,
                );
                let row1_blocks: &[BlockQ4_K] = std::slice::from_raw_parts(
                    weight_ptr.add((i_row + 1) * work.row_stride)
                        as *const BlockQ4_K,
                    work.nb,
                );

                for t in 0..n_tokens_in_block {
                    let input_slice =
                        std::slice::from_raw_parts(input_ptrs[t], work.nb);
                    let (r0, r1) = vec_dot_q4_k_q8_k_2rows_1input(
                        row0_blocks,
                        row1_blocks,
                        input_slice,
                    );
                    *output_ptr
                        .add((token_start + t) * work.out_features + i_row) =
                        r0;
                    *output_ptr.add(
                        (token_start + t) * work.out_features + i_row + 1,
                    ) = r1;
                }
                i_row += 2;
            }

            // Handle last row if odd number
            if i_row < row_end {
                let row_blocks: &[BlockQ4_K] = std::slice::from_raw_parts(
                    weight_ptr.add(i_row * work.row_stride) as *const BlockQ4_K,
                    work.nb,
                );
                for t in 0..n_tokens_in_block {
                    let input_slice =
                        std::slice::from_raw_parts(input_ptrs[t], work.nb);
                    let result = vec_dot_q4_k_q8_k(row_blocks, input_slice);
                    *output_ptr
                        .add((token_start + t) * work.out_features + i_row) =
                        result;
                }
            }
        }

        unsafe {
            crate::backend::thread_pool::parallel_stealing_raw(
                total_blocks,
                n_threads,
                block_work_fn,
                &work as *const _ as *const u8,
            );
        }
    }

    Ok(())
}

/// Batched GEMV for Q5_K: narrow path (batch <= 16) or block-tiling (batch > 16)
pub fn mul_mat_q5_k(
    weight_data: &[u8],
    weight_stride: usize,
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_tokens: usize,
    n_threads: usize,
) -> Result<(), String> {
    if n_threads <= 1 {
        return Err(format!(
            "GEMM requires n_threads > 1, got n_threads={}. For single-token inference, use gemv_q5_k_transposed.",
            n_threads
        ));
    }

    let nb = in_features / QK_K;
    let row_stride = if weight_stride > 0 {
        weight_stride
    } else {
        nb * std::mem::size_of::<BlockQ5_K>()
    };

    if n_tokens <= TILED_MICRO {
        // Narrow path (batch <= 16): memory-bound case
        // Process weights row by row, reusing each weight row across all tokens
        #[repr(C)]
        struct NarrowWork {
            output_ptr: usize,
            weight_ptr: usize,
            input_ptr: usize,
            out_features: usize,
            n_tokens: usize,
            nb: usize,
            row_stride: usize,
        }

        let work = NarrowWork {
            output_ptr: output.as_mut_ptr() as usize,
            weight_ptr: weight_data.as_ptr() as usize,
            input_ptr: input.as_ptr() as usize,
            out_features,
            n_tokens,
            nb,
            row_stride,
        };

        unsafe fn narrow_work_fn(row_idx: usize, _tid: usize, data: *const u8) {
            let work = &*(data as *const NarrowWork);
            let output_ptr = work.output_ptr as *mut f32;
            let weight_ptr = work.weight_ptr as *const u8;
            let input_ptr = work.input_ptr as *const BlockQ8_K;

            let row_blocks: &[BlockQ5_K] = std::slice::from_raw_parts(
                weight_ptr.add(row_idx * work.row_stride) as *const BlockQ5_K,
                work.nb,
            );

            for t in 0..work.n_tokens {
                let input_slice = std::slice::from_raw_parts(
                    input_ptr.add(t * work.nb),
                    work.nb,
                );
                let result = vec_dot_q5_k_q8_k(row_blocks, input_slice);
                *output_ptr.add(t * work.out_features + row_idx) = result;
            }
        }

        unsafe {
            crate::backend::thread_pool::parallel_stealing_raw(
                out_features,
                n_threads,
                narrow_work_fn,
                &work as *const _ as *const u8,
            );
        }
    } else {
        // Standard path (batch > 16): parallel block-tiling
        // 16 tokens × 16 rows, weight reused in L1 cache
        let n_blk0 = (out_features + BLK_0 - 1) / BLK_0;
        let n_blk1 = (n_tokens + BLK_1 - 1) / BLK_1;
        let total_blocks = n_blk0 * n_blk1;

        #[repr(C)]
        struct BlockWork {
            output_ptr: usize,
            weight_ptr: usize,
            input_ptr: usize,
            out_features: usize,
            n_tokens: usize,
            nb: usize,
            row_stride: usize,
            n_blk1: usize,
        }

        let work = BlockWork {
            output_ptr: output.as_mut_ptr() as usize,
            weight_ptr: weight_data.as_ptr() as usize,
            input_ptr: input.as_ptr() as usize,
            out_features,
            n_tokens,
            nb,
            row_stride,
            n_blk1,
        };

        unsafe fn block_work_fn(blk_idx: usize, _tid: usize, data: *const u8) {
            let work = &*(data as *const BlockWork);
            let output_ptr = work.output_ptr as *mut f32;
            let weight_ptr = work.weight_ptr as *const u8;
            let input_ptr = work.input_ptr as *const BlockQ8_K;

            let blk0 = blk_idx / work.n_blk1;
            let blk1 = blk_idx % work.n_blk1;

            let row_start = blk0 * BLK_0;
            let row_end = (row_start + BLK_0).min(work.out_features);
            let token_start = blk1 * BLK_1;
            let token_end = (token_start + BLK_1).min(work.n_tokens);
            let n_rows = row_end - row_start;
            let n_tokens_in_block = token_end - token_start;

            // Precompute input pointers for all tokens in this block
            let mut input_ptrs: [*const BlockQ8_K; BLK_1] =
                [std::ptr::null(); BLK_1];
            for t in 0..n_tokens_in_block {
                input_ptrs[t] = input_ptr.add((token_start + t) * work.nb);
            }

            // Process row by row - weight reuse optimization!
            // Each weight row is loaded once and used for all tokens
            for i_row in row_start..row_end {
                let row_blocks: &[BlockQ5_K] = std::slice::from_raw_parts(
                    weight_ptr.add(i_row * work.row_stride) as *const BlockQ5_K,
                    work.nb,
                );

                // Compute dot products for all tokens using this weight row
                for t in 0..n_tokens_in_block {
                    let input_slice =
                        std::slice::from_raw_parts(input_ptrs[t], work.nb);
                    let result = vec_dot_q5_k_q8_k(row_blocks, input_slice);
                    *output_ptr
                        .add((token_start + t) * work.out_features + i_row) =
                        result;
                }
            }
        }

        unsafe {
            crate::backend::thread_pool::parallel_stealing_raw(
                total_blocks,
                n_threads,
                block_work_fn,
                &work as *const _ as *const u8,
            );
        }
    }

    Ok(())
}

/// Batched GEMV for Q6_K: narrow path (batch <= 16) or block-tiling (batch > 16)
pub fn mul_mat_q6_k(
    weight_data: &[u8],
    weight_stride: usize,
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_tokens: usize,
    n_threads: usize,
) -> Result<(), String> {
    if n_threads <= 1 {
        return Err(format!(
            "GEMM requires n_threads > 1, got n_threads={}. For single-token inference, use gemv_q6_k_transposed.",
            n_threads
        ));
    }

    let nb = in_features / QK_K;
    let row_stride = if weight_stride > 0 {
        weight_stride
    } else {
        nb * std::mem::size_of::<BlockQ6_K>()
    };

    if n_tokens <= TILED_MICRO {
        // Narrow path (batch <= 16): memory-bound case
        // Process weights row by row, reusing each weight row across all tokens
        #[repr(C)]
        struct NarrowWork {
            output_ptr: usize,
            weight_ptr: usize,
            input_ptr: usize,
            out_features: usize,
            n_tokens: usize,
            nb: usize,
            row_stride: usize,
        }

        let work = NarrowWork {
            output_ptr: output.as_mut_ptr() as usize,
            weight_ptr: weight_data.as_ptr() as usize,
            input_ptr: input.as_ptr() as usize,
            out_features,
            n_tokens,
            nb,
            row_stride,
        };

        unsafe fn narrow_work_fn(row_idx: usize, _tid: usize, data: *const u8) {
            let work = &*(data as *const NarrowWork);
            let output_ptr = work.output_ptr as *mut f32;
            let weight_ptr = work.weight_ptr as *const u8;
            let input_ptr = work.input_ptr as *const BlockQ8_K;

            let row_blocks: &[BlockQ6_K] = std::slice::from_raw_parts(
                weight_ptr.add(row_idx * work.row_stride) as *const BlockQ6_K,
                work.nb,
            );

            for t in 0..work.n_tokens {
                let input_slice = std::slice::from_raw_parts(
                    input_ptr.add(t * work.nb),
                    work.nb,
                );
                let result = vec_dot_q6_k_q8_k(row_blocks, input_slice);
                *output_ptr.add(t * work.out_features + row_idx) = result;
            }
        }

        unsafe {
            crate::backend::thread_pool::parallel_stealing_raw(
                out_features,
                n_threads,
                narrow_work_fn,
                &work as *const _ as *const u8,
            );
        }
    } else {
        // Standard path (batch > 16): parallel block-tiling
        // 16 tokens × 16 rows, weight reused in L1 cache
        let n_blk0 = (out_features + BLK_0 - 1) / BLK_0;
        let n_blk1 = (n_tokens + BLK_1 - 1) / BLK_1;
        let total_blocks = n_blk0 * n_blk1;

        #[repr(C)]
        struct BlockWork {
            output_ptr: usize,
            weight_ptr: usize,
            input_ptr: usize,
            out_features: usize,
            n_tokens: usize,
            nb: usize,
            row_stride: usize,
            n_blk1: usize,
        }

        let work = BlockWork {
            output_ptr: output.as_mut_ptr() as usize,
            weight_ptr: weight_data.as_ptr() as usize,
            input_ptr: input.as_ptr() as usize,
            out_features,
            n_tokens,
            nb,
            row_stride,
            n_blk1,
        };

        unsafe fn block_work_fn(blk_idx: usize, _tid: usize, data: *const u8) {
            let work = &*(data as *const BlockWork);
            let output_ptr = work.output_ptr as *mut f32;
            let weight_ptr = work.weight_ptr as *const u8;
            let input_ptr = work.input_ptr as *const BlockQ8_K;

            let blk0 = blk_idx / work.n_blk1;
            let blk1 = blk_idx % work.n_blk1;

            let row_start = blk0 * BLK_0;
            let row_end = (row_start + BLK_0).min(work.out_features);
            let token_start = blk1 * BLK_1;
            let token_end = (token_start + BLK_1).min(work.n_tokens);
            let n_tokens_in_block = token_end - token_start;

            // Precompute input pointers for all tokens in this block
            let mut input_ptrs: [*const BlockQ8_K; BLK_1] =
                [std::ptr::null(); BLK_1];
            for t in 0..n_tokens_in_block {
                input_ptrs[t] = input_ptr.add((token_start + t) * work.nb);
            }

            // Process two rows at a time using MMLA for better memory bandwidth
            // Fallback to single-row for the last row if odd number
            let mut i_row = row_start;
            while i_row + 1 < row_end {
                let row0_blocks: &[BlockQ6_K] = std::slice::from_raw_parts(
                    weight_ptr.add(i_row * work.row_stride) as *const BlockQ6_K,
                    work.nb,
                );
                let row1_blocks: &[BlockQ6_K] = std::slice::from_raw_parts(
                    weight_ptr.add((i_row + 1) * work.row_stride)
                        as *const BlockQ6_K,
                    work.nb,
                );

                for t in 0..n_tokens_in_block {
                    let input_slice =
                        std::slice::from_raw_parts(input_ptrs[t], work.nb);
                    let (r0, r1) = vec_dot_q6_k_q8_k_2rows_1input(
                        row0_blocks,
                        row1_blocks,
                        input_slice,
                    );
                    *output_ptr
                        .add((token_start + t) * work.out_features + i_row) =
                        r0;
                    *output_ptr.add(
                        (token_start + t) * work.out_features + i_row + 1,
                    ) = r1;
                }
                i_row += 2;
            }

            // Handle last row if odd number
            if i_row < row_end {
                let row_blocks: &[BlockQ6_K] = std::slice::from_raw_parts(
                    weight_ptr.add(i_row * work.row_stride) as *const BlockQ6_K,
                    work.nb,
                );
                for t in 0..n_tokens_in_block {
                    let input_slice =
                        std::slice::from_raw_parts(input_ptrs[t], work.nb);
                    let result = vec_dot_q6_k_q8_k(row_blocks, input_slice);
                    *output_ptr
                        .add((token_start + t) * work.out_features + i_row) =
                        result;
                }
            }
        }

        unsafe {
            crate::backend::thread_pool::parallel_stealing_raw(
                total_blocks,
                n_threads,
                block_work_fn,
                &work as *const _ as *const u8,
            );
        }
    }

    Ok(())
}

/// Batched GEMV for IQ4_XS: narrow path (batch <= 16) or block-tiling (batch > 16)
pub fn mul_mat_iq4_xs(
    weight_data: &[u8],
    weight_stride: usize,
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_tokens: usize,
    n_threads: usize,
) -> Result<(), String> {
    if n_threads <= 1 {
        return Err(format!(
            "GEMM requires n_threads > 1, got n_threads={}. For single-token inference, use gemv_iq4_xs_transposed.",
            n_threads
        ));
    }

    let nb = in_features / QK_K;
    let row_stride = if weight_stride > 0 {
        weight_stride
    } else {
        nb * std::mem::size_of::<BlockIQ4XS>()
    };

    if n_tokens <= TILED_MICRO {
        // Narrow path (batch <= 16): memory-bound case
        // Process weights row by row, reusing each weight row across all tokens
        #[repr(C)]
        struct NarrowWork {
            output_ptr: usize,
            weight_ptr: usize,
            input_ptr: usize,
            out_features: usize,
            n_tokens: usize,
            nb: usize,
            row_stride: usize,
        }

        let work = NarrowWork {
            output_ptr: output.as_mut_ptr() as usize,
            weight_ptr: weight_data.as_ptr() as usize,
            input_ptr: input.as_ptr() as usize,
            out_features,
            n_tokens,
            nb,
            row_stride,
        };

        unsafe fn narrow_work_fn(row_idx: usize, _tid: usize, data: *const u8) {
            let work = &*(data as *const NarrowWork);
            let output_ptr = work.output_ptr as *mut f32;
            let weight_ptr = work.weight_ptr as *const u8;
            let input_ptr = work.input_ptr as *const BlockQ8_K;

            let row_blocks: &[BlockIQ4XS] = std::slice::from_raw_parts(
                weight_ptr.add(row_idx * work.row_stride) as *const BlockIQ4XS,
                work.nb,
            );

            for t in 0..work.n_tokens {
                let input_slice = std::slice::from_raw_parts(
                    input_ptr.add(t * work.nb),
                    work.nb,
                );
                let result = vec_dot_iq4_xs_q8_k(row_blocks, input_slice);
                *output_ptr.add(t * work.out_features + row_idx) = result;
            }
        }

        unsafe {
            crate::backend::thread_pool::parallel_stealing_raw(
                out_features,
                n_threads,
                narrow_work_fn,
                &work as *const _ as *const u8,
            );
        }
    } else {
        // Standard path (batch > 16): parallel block-tiling
        // 16 tokens × 16 rows, weight reused in L1 cache
        let n_blk0 = (out_features + BLK_0 - 1) / BLK_0;
        let n_blk1 = (n_tokens + BLK_1 - 1) / BLK_1;
        let total_blocks = n_blk0 * n_blk1;

        #[repr(C)]
        struct BlockWork {
            output_ptr: usize,
            weight_ptr: usize,
            input_ptr: usize,
            out_features: usize,
            n_tokens: usize,
            nb: usize,
            row_stride: usize,
            n_blk1: usize,
        }

        let work = BlockWork {
            output_ptr: output.as_mut_ptr() as usize,
            weight_ptr: weight_data.as_ptr() as usize,
            input_ptr: input.as_ptr() as usize,
            out_features,
            n_tokens,
            nb,
            row_stride,
            n_blk1,
        };

        unsafe fn block_work_fn(blk_idx: usize, _tid: usize, data: *const u8) {
            let work = &*(data as *const BlockWork);
            let output_ptr = work.output_ptr as *mut f32;
            let weight_ptr = work.weight_ptr as *const u8;
            let input_ptr = work.input_ptr as *const BlockQ8_K;

            let mut tmp = [0.0f32; BLK_0];

            let blk0 = blk_idx / work.n_blk1;
            let blk1 = blk_idx % work.n_blk1;

            let row_start = blk0 * BLK_0;
            let row_end = (row_start + BLK_0).min(work.out_features);
            let token_start = blk1 * BLK_1;
            let token_end = (token_start + BLK_1).min(work.n_tokens);

            for t in token_start..token_end {
                let input_slice = std::slice::from_raw_parts(
                    input_ptr.add(t * work.nb),
                    work.nb,
                );

                for i_row in row_start..row_end {
                    let row_blocks: &[BlockIQ4XS] = std::slice::from_raw_parts(
                        weight_ptr.add(i_row * work.row_stride)
                            as *const BlockIQ4XS,
                        work.nb,
                    );
                    tmp[i_row - row_start] =
                        vec_dot_iq4_xs_q8_k(row_blocks, input_slice);
                }

                for i_row in row_start..row_end {
                    *output_ptr.add(t * work.out_features + i_row) =
                        tmp[i_row - row_start];
                }
            }
        }

        unsafe {
            crate::backend::thread_pool::parallel_stealing_raw(
                total_blocks,
                n_threads,
                block_work_fn,
                &work as *const _ as *const u8,
            );
        }
    }

    Ok(())
}

/// Batched GEMV for Q4_0 with three-path GEMM optimization:
/// - batch <= 16 (narrow path): weight-centric, memory-bound case
/// - batch > 16 (standard path): block-tiling for L1 cache reuse
/// Batched GEMV for Q4_0: narrow path (batch <= 16) or block-tiling (batch > 16)
pub fn mul_mat_q4_0(
    weight_data: &[u8],
    weight_stride: usize,
    input: &[BlockQ8_0],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_tokens: usize,
    n_threads: usize,
) -> Result<(), String> {
    if n_threads <= 1 {
        return Err(format!(
            "GEMM requires n_threads > 1, got n_threads={}. For single-token inference, use gemv_q4_0_transposed.",
            n_threads
        ));
    }

    let nb = in_features / QK4_0;
    let row_stride = weight_stride;

    if n_tokens <= TILED_MICRO {
        // Narrow path (batch <= 16): memory-bound case
        // Process weights row by row, reusing each weight row across all tokens
        #[repr(C)]
        struct NarrowWork {
            output_ptr: usize,
            weight_ptr: usize,
            input_ptr: usize,
            out_features: usize,
            n_tokens: usize,
            nb: usize,
            row_stride: usize,
        }

        let work = NarrowWork {
            output_ptr: output.as_mut_ptr() as usize,
            weight_ptr: weight_data.as_ptr() as usize,
            input_ptr: input.as_ptr() as usize,
            out_features,
            n_tokens,
            nb,
            row_stride,
        };

        unsafe fn narrow_work_fn(row_idx: usize, _tid: usize, data: *const u8) {
            let work = &*(data as *const NarrowWork);
            let output_ptr = work.output_ptr as *mut f32;
            let weight_ptr = work.weight_ptr as *const u8;
            let input_ptr = work.input_ptr as *const BlockQ8_0;

            let row_blocks: &[BlockQ4_0] = std::slice::from_raw_parts(
                weight_ptr.add(row_idx * work.row_stride) as *const BlockQ4_0,
                work.nb,
            );

            for t in 0..work.n_tokens {
                let input_slice = std::slice::from_raw_parts(
                    input_ptr.add(t * work.nb),
                    work.nb,
                );
                let result = vec_dot_q4_0_q8_0(row_blocks, input_slice);
                *output_ptr.add(t * work.out_features + row_idx) = result;
            }
        }

        unsafe {
            crate::backend::thread_pool::parallel_stealing_raw(
                out_features,
                n_threads,
                narrow_work_fn,
                &work as *const _ as *const u8,
            );
        }
    } else {
        // Standard path (batch > 16): parallel block-tiling
        // 16 tokens × 16 rows, weight reused in L1 cache
        let n_blk0 = (out_features + BLK_0 - 1) / BLK_0;
        let n_blk1 = (n_tokens + BLK_1 - 1) / BLK_1;
        let total_blocks = n_blk0 * n_blk1;

        #[repr(C)]
        struct BlockWork {
            output_ptr: usize,
            weight_ptr: usize,
            input_ptr: usize,
            out_features: usize,
            n_tokens: usize,
            nb: usize,
            row_stride: usize,
            n_blk1: usize,
        }

        let work = BlockWork {
            output_ptr: output.as_mut_ptr() as usize,
            weight_ptr: weight_data.as_ptr() as usize,
            input_ptr: input.as_ptr() as usize,
            out_features,
            n_tokens,
            nb,
            row_stride,
            n_blk1,
        };

        unsafe fn block_work_fn(blk_idx: usize, _tid: usize, data: *const u8) {
            let work = &*(data as *const BlockWork);
            let output_ptr = work.output_ptr as *mut f32;
            let weight_ptr = work.weight_ptr as *const u8;
            let input_ptr = work.input_ptr as *const BlockQ8_0;

            let mut tmp = [0.0f32; BLK_0];

            let blk0 = blk_idx / work.n_blk1;
            let blk1 = blk_idx % work.n_blk1;

            let row_start = blk0 * BLK_0;
            let row_end = (row_start + BLK_0).min(work.out_features);
            let token_start = blk1 * BLK_1;
            let token_end = (token_start + BLK_1).min(work.n_tokens);

            for t in token_start..token_end {
                let input_slice = std::slice::from_raw_parts(
                    input_ptr.add(t * work.nb),
                    work.nb,
                );

                for i_row in row_start..row_end {
                    let row_blocks: &[BlockQ4_0] = std::slice::from_raw_parts(
                        weight_ptr.add(i_row * work.row_stride)
                            as *const BlockQ4_0,
                        work.nb,
                    );
                    tmp[i_row - row_start] =
                        vec_dot_q4_0_q8_0(row_blocks, input_slice);
                }

                for i_row in row_start..row_end {
                    *output_ptr.add(t * work.out_features + i_row) =
                        tmp[i_row - row_start];
                }
            }
        }

        unsafe {
            crate::backend::thread_pool::parallel_stealing_raw(
                total_blocks,
                n_threads,
                block_work_fn,
                &work as *const _ as *const u8,
            );
        }
    }

    Ok(())
}

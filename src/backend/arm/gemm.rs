// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

// GEMM architecture:
// - Single-threaded kernel that processes a range of rows/columns
// - External scheduler with work-stealing for parallelism
// - Dynamic chunk size: start from 16, adapt for thread count

use crate::types::{
    BlockIQ4NL, BlockIQ4XS, BlockQ4_0, BlockQ4_K, BlockQ5_K, BlockQ6_K,
    BlockQ8_0, BlockQ8_K, QK_K,
};

use super::vec_dot::{
    has_mmla, vec_dot_iq4_nl_q8_0, vec_dot_iq4_xs_q8_k, vec_dot_q4_0_q8_0,
    vec_dot_q4_k_q8_k, vec_dot_q4_k_q8_k_2rows, vec_dot_q4_k_q8_k_2rows_1input,
    vec_dot_q5_k_q8_k, vec_dot_q5_k_q8_k_2rows_1input, vec_dot_q6_k_q8_k,
    vec_dot_q6_k_q8_k_2rows_1input, vec_dot_q6_k_q8_k_2rows_1input_mmla,
};

// Microtile size for block-tiling
const MICRO: usize = 16;

// Block-tiling for prefill
const BLK_0: usize = 16;
const BLK_1: usize = 16;

// Legacy constants for compatibility
const TILED_MICRO: usize = 16;
const QK4_0: usize = 32;

/// Compute chunk parameters for work-stealing scheduler:
/// - Start with chunk_size = 16 (MICRO)
/// - Step down if too few chunks to saturate cores
/// - Ensure n_chunks >= n_threads * 4
#[inline]
fn compute_chunk_params(
    nr0: usize,
    nr1: usize,
    n_threads: usize,
) -> (usize, usize, usize) {
    let mut chunk_size = MICRO;
    let mut nchunk0 = (nr0 + chunk_size - 1) / chunk_size;
    let mut nchunk1 = (nr1 + chunk_size - 1) / chunk_size;

    // If chunking is poor for number of threads, re-chunk by thread
    if nchunk0 * nchunk1 < n_threads * 4 {
        // Distribute work based on which dimension is larger
        if nr0 > nr1 {
            nchunk0 = n_threads;
            nchunk1 = 1;
        } else {
            nchunk0 = 1;
            nchunk1 = n_threads;
        }
        chunk_size = 0; // Not used when chunking by thread
    }

    (nchunk0, nchunk1, chunk_size)
}

/// Single-threaded Q4_K GEMM kernel: compute dst[ir0_start:ir0_end, ir1_start:ir1_end]
/// This is the core computation function, no parallelism inside.
#[inline(always)]
unsafe fn gemm_q4_k_one_chunk(
    weight_ptr: *const u8,
    input_ptr: *const BlockQ8_K,
    output_ptr: *mut f32,
    nb: usize,
    row_stride: usize,
    out_features: usize,
    ir0_start: usize,
    ir0_end: usize,
    ir1_start: usize,
    ir1_end: usize,
) {
    // Process 16x16 microtiles for better cache locality
    for iir1 in (ir1_start..ir1_end).step_by(MICRO) {
        let ir1_block_end = (iir1 + MICRO).min(ir1_end);

        for iir0 in (ir0_start..ir0_end).step_by(MICRO) {
            let ir0_block_end = (iir0 + MICRO).min(ir0_end);

            // Process microtile
            for ir1 in iir1..ir1_block_end {
                let input_slice =
                    std::slice::from_raw_parts(input_ptr.add(ir1 * nb), nb);

                for ir0 in iir0..ir0_block_end {
                    let row_blocks: &[BlockQ4_K] = std::slice::from_raw_parts(
                        weight_ptr.add(ir0 * row_stride) as *const BlockQ4_K,
                        nb,
                    );
                    let result = vec_dot_q4_k_q8_k(row_blocks, input_slice);
                    *output_ptr.add(ir1 * out_features + ir0) = result;
                }
            }
        }
    }
}

/// Batched GEMV for Q4_K:
/// - Single-threaded kernel (gemm_q4_k_one_chunk)
/// - External parallelism with work-stealing
/// - Dynamic chunk size from 16 up to thread count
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
    let nb = in_features / QK_K;
    let row_stride = if weight_stride > 0 {
        weight_stride
    } else {
        nb * std::mem::size_of::<BlockQ4_K>()
    };

    // Compute chunk parameters for work-stealing
    let (nchunk0, nchunk1, chunk_size) =
        compute_chunk_params(out_features, n_tokens, n_threads);
    let n_chunks = nchunk0 * nchunk1;
    let dr0 = (out_features + nchunk0 - 1) / nchunk0;
    let dr1 = (n_tokens + nchunk1 - 1) / nchunk1;

    // Work data for parallel scheduler
    #[repr(C)]
    struct Work {
        weight_ptr: usize,
        input_ptr: usize,
        output_ptr: usize,
        nb: usize,
        row_stride: usize,
        out_features: usize,
        n_tokens: usize,
        nchunk0: usize,
        dr0: usize,
        dr1: usize,
    }

    let work = Work {
        weight_ptr: weight_data.as_ptr() as usize,
        input_ptr: input.as_ptr() as usize,
        output_ptr: output.as_mut_ptr() as usize,
        nb,
        row_stride,
        out_features,
        n_tokens,
        nchunk0,
        dr0,
        dr1,
    };

    // Scheduler function: each thread picks chunks via work-stealing
    unsafe fn work_fn(chunk_idx: usize, _tid: usize, data: *const u8) {
        let work = &*(data as *const Work);

        // Decode 2D chunk index to row/column ranges
        let ichunk0 = chunk_idx % work.nchunk0;
        let ichunk1 = chunk_idx / work.nchunk0;

        let ir0_start = ichunk0 * work.dr0;
        let ir0_end = (ir0_start + work.dr0).min(work.out_features);
        let ir1_start = ichunk1 * work.dr1;
        let ir1_end = (ir1_start + work.dr1).min(work.n_tokens);

        // Call single-threaded kernel
        gemm_q4_k_one_chunk(
            work.weight_ptr as *const u8,
            work.input_ptr as *const BlockQ8_K,
            work.output_ptr as *mut f32,
            work.nb,
            work.row_stride,
            work.out_features,
            ir0_start,
            ir0_end,
            ir1_start,
            ir1_end,
        );
    }

    unsafe {
        crate::backend::thread_pool::parallel_stealing_raw(
            n_chunks,
            n_threads,
            work_fn,
            &work as *const _ as *const u8,
        );
    }

    Ok(())
}

/// Single-threaded Q5_K GEMM kernel
/// Uses tmp array for better cache locality
#[inline(always)]
unsafe fn gemm_q5_k_one_chunk(
    weight_ptr: *const u8,
    input_ptr: *const BlockQ8_K,
    output_ptr: *mut f32,
    nb: usize,
    row_stride: usize,
    out_features: usize,
    ir0_start: usize,
    ir0_end: usize,
    ir1_start: usize,
    ir1_end: usize,
) {
    // Stack-allocated tmp array for cache-friendly writes
    let mut tmp: [f32; 16] = [0.0; 16];

    for iir1 in (ir1_start..ir1_end).step_by(MICRO) {
        let ir1_block_end = (iir1 + MICRO).min(ir1_end);

        for iir0 in (ir0_start..ir0_end).step_by(MICRO) {
            let ir0_block_end = (iir0 + MICRO).min(ir0_end);
            let n_rows = ir0_block_end - iir0;

            for ir1 in iir1..ir1_block_end {
                let input_ptr_offset = input_ptr.add(ir1 * nb) as *const u8;

                // Compute into tmp array using raw pointer interface (zero overhead)
                for (idx, ir0) in (iir0..ir0_block_end).enumerate() {
                    let weight_ptr_offset = weight_ptr.add(ir0 * row_stride);
                    tmp[idx] = super::vec_dot::vec_dot_q5_k_q8_k_raw(
                        weight_ptr_offset,
                        input_ptr_offset,
                        nb,
                    );
                }

                // Batch write to output
                std::ptr::copy_nonoverlapping(
                    tmp.as_ptr(),
                    output_ptr.add(ir1 * out_features + iir0),
                    n_rows,
                );
            }
        }
    }
}

/// Batched GEMV for Q5_K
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
    let nb = in_features / QK_K;
    let row_stride = if weight_stride > 0 {
        weight_stride
    } else {
        nb * std::mem::size_of::<BlockQ5_K>()
    };

    let (nchunk0, nchunk1, _chunk_size) =
        compute_chunk_params(out_features, n_tokens, n_threads);
    let n_chunks = nchunk0 * nchunk1;
    let dr0 = (out_features + nchunk0 - 1) / nchunk0;
    let dr1 = (n_tokens + nchunk1 - 1) / nchunk1;

    #[repr(C)]
    struct Work {
        weight_ptr: usize,
        input_ptr: usize,
        output_ptr: usize,
        nb: usize,
        row_stride: usize,
        out_features: usize,
        n_tokens: usize,
        nchunk0: usize,
        dr0: usize,
        dr1: usize,
    }

    let work = Work {
        weight_ptr: weight_data.as_ptr() as usize,
        input_ptr: input.as_ptr() as usize,
        output_ptr: output.as_mut_ptr() as usize,
        nb,
        row_stride,
        out_features,
        n_tokens,
        nchunk0,
        dr0,
        dr1,
    };

    unsafe fn work_fn(chunk_idx: usize, _tid: usize, data: *const u8) {
        let work = &*(data as *const Work);
        let ichunk0 = chunk_idx % work.nchunk0;
        let ichunk1 = chunk_idx / work.nchunk0;

        let ir0_start = ichunk0 * work.dr0;
        let ir0_end = (ir0_start + work.dr0).min(work.out_features);
        let ir1_start = ichunk1 * work.dr1;
        let ir1_end = (ir1_start + work.dr1).min(work.n_tokens);

        gemm_q5_k_one_chunk(
            work.weight_ptr as *const u8,
            work.input_ptr as *const BlockQ8_K,
            work.output_ptr as *mut f32,
            work.nb,
            work.row_stride,
            work.out_features,
            ir0_start,
            ir0_end,
            ir1_start,
            ir1_end,
        );
    }

    unsafe {
        crate::backend::thread_pool::parallel_stealing_raw(
            n_chunks,
            n_threads,
            work_fn,
            &work as *const _ as *const u8,
        );
    }

    Ok(())
}

/// Single-threaded Q6_K GEMM kernel
#[inline(always)]
unsafe fn gemm_q6_k_one_chunk(
    weight_ptr: *const u8,
    input_ptr: *const BlockQ8_K,
    output_ptr: *mut f32,
    nb: usize,
    row_stride: usize,
    out_features: usize,
    ir0_start: usize,
    ir0_end: usize,
    ir1_start: usize,
    ir1_end: usize,
    use_mmla: bool,
) {
    for iir1 in (ir1_start..ir1_end).step_by(MICRO) {
        let ir1_block_end = (iir1 + MICRO).min(ir1_end);

        for iir0 in (ir0_start..ir0_end).step_by(MICRO) {
            let ir0_block_end = (iir0 + MICRO).min(ir0_end);

            for ir1 in iir1..ir1_block_end {
                let input_slice =
                    std::slice::from_raw_parts(input_ptr.add(ir1 * nb), nb);

                // Process two rows at a time for better memory bandwidth
                let mut ir0 = iir0;
                while ir0 + 1 < ir0_block_end {
                    let row0_blocks: &[BlockQ6_K] = std::slice::from_raw_parts(
                        weight_ptr.add(ir0 * row_stride) as *const BlockQ6_K,
                        nb,
                    );
                    let row1_blocks: &[BlockQ6_K] = std::slice::from_raw_parts(
                        weight_ptr.add((ir0 + 1) * row_stride)
                            as *const BlockQ6_K,
                        nb,
                    );
                    let (r0, r1) = if use_mmla {
                        vec_dot_q6_k_q8_k_2rows_1input_mmla(
                            row0_blocks,
                            row1_blocks,
                            input_slice,
                        )
                    } else {
                        vec_dot_q6_k_q8_k_2rows_1input(
                            row0_blocks,
                            row1_blocks,
                            input_slice,
                        )
                    };
                    *output_ptr.add(ir1 * out_features + ir0) = r0;
                    *output_ptr.add(ir1 * out_features + ir0 + 1) = r1;
                    ir0 += 2;
                }

                if ir0 < ir0_block_end {
                    let row_blocks: &[BlockQ6_K] = std::slice::from_raw_parts(
                        weight_ptr.add(ir0 * row_stride) as *const BlockQ6_K,
                        nb,
                    );
                    let result = vec_dot_q6_k_q8_k(row_blocks, input_slice);
                    *output_ptr.add(ir1 * out_features + ir0) = result;
                }
            }
        }
    }
}

/// Batched GEMV for Q6_K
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
    let nb = in_features / QK_K;
    let row_stride = if weight_stride > 0 {
        weight_stride
    } else {
        nb * std::mem::size_of::<BlockQ6_K>()
    };

    let use_mmla = has_mmla();
    let (nchunk0, nchunk1, _chunk_size) =
        compute_chunk_params(out_features, n_tokens, n_threads);
    let n_chunks = nchunk0 * nchunk1;
    let dr0 = (out_features + nchunk0 - 1) / nchunk0;
    let dr1 = (n_tokens + nchunk1 - 1) / nchunk1;

    #[repr(C)]
    struct Work {
        weight_ptr: usize,
        input_ptr: usize,
        output_ptr: usize,
        nb: usize,
        row_stride: usize,
        out_features: usize,
        n_tokens: usize,
        nchunk0: usize,
        dr0: usize,
        dr1: usize,
        use_mmla: bool,
    }

    let work = Work {
        weight_ptr: weight_data.as_ptr() as usize,
        input_ptr: input.as_ptr() as usize,
        output_ptr: output.as_mut_ptr() as usize,
        nb,
        row_stride,
        out_features,
        n_tokens,
        nchunk0,
        dr0,
        dr1,
        use_mmla,
    };

    unsafe fn work_fn(chunk_idx: usize, _tid: usize, data: *const u8) {
        let work = &*(data as *const Work);
        let ichunk0 = chunk_idx % work.nchunk0;
        let ichunk1 = chunk_idx / work.nchunk0;

        let ir0_start = ichunk0 * work.dr0;
        let ir0_end = (ir0_start + work.dr0).min(work.out_features);
        let ir1_start = ichunk1 * work.dr1;
        let ir1_end = (ir1_start + work.dr1).min(work.n_tokens);

        gemm_q6_k_one_chunk(
            work.weight_ptr as *const u8,
            work.input_ptr as *const BlockQ8_K,
            work.output_ptr as *mut f32,
            work.nb,
            work.row_stride,
            work.out_features,
            ir0_start,
            ir0_end,
            ir1_start,
            ir1_end,
            work.use_mmla,
        );
    }

    unsafe {
        crate::backend::thread_pool::parallel_stealing_raw(
            n_chunks,
            n_threads,
            work_fn,
            &work as *const _ as *const u8,
        );
    }

    Ok(())
}

/// Single-threaded IQ4_XS GEMM kernel
#[inline(always)]
unsafe fn gemm_iq4_xs_one_chunk(
    weight_ptr: *const u8,
    input_ptr: *const BlockQ8_K,
    output_ptr: *mut f32,
    nb: usize,
    row_stride: usize,
    out_features: usize,
    ir0_start: usize,
    ir0_end: usize,
    ir1_start: usize,
    ir1_end: usize,
) {
    for iir1 in (ir1_start..ir1_end).step_by(MICRO) {
        let ir1_block_end = (iir1 + MICRO).min(ir1_end);

        for iir0 in (ir0_start..ir0_end).step_by(MICRO) {
            let ir0_block_end = (iir0 + MICRO).min(ir0_end);

            for ir1 in iir1..ir1_block_end {
                let input_slice =
                    std::slice::from_raw_parts(input_ptr.add(ir1 * nb), nb);

                for ir0 in iir0..ir0_block_end {
                    let row_blocks: &[BlockIQ4XS] = std::slice::from_raw_parts(
                        weight_ptr.add(ir0 * row_stride) as *const BlockIQ4XS,
                        nb,
                    );
                    let result = vec_dot_iq4_xs_q8_k(row_blocks, input_slice);
                    *output_ptr.add(ir1 * out_features + ir0) = result;
                }
            }
        }
    }
}

/// Batched GEMV for IQ4_XS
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
    let nb = in_features / QK_K;
    let row_stride = if weight_stride > 0 {
        weight_stride
    } else {
        nb * std::mem::size_of::<BlockIQ4XS>()
    };

    let (nchunk0, nchunk1, _chunk_size) =
        compute_chunk_params(out_features, n_tokens, n_threads);
    let n_chunks = nchunk0 * nchunk1;
    let dr0 = (out_features + nchunk0 - 1) / nchunk0;
    let dr1 = (n_tokens + nchunk1 - 1) / nchunk1;

    #[repr(C)]
    struct Work {
        weight_ptr: usize,
        input_ptr: usize,
        output_ptr: usize,
        nb: usize,
        row_stride: usize,
        out_features: usize,
        n_tokens: usize,
        nchunk0: usize,
        dr0: usize,
        dr1: usize,
    }

    let work = Work {
        weight_ptr: weight_data.as_ptr() as usize,
        input_ptr: input.as_ptr() as usize,
        output_ptr: output.as_mut_ptr() as usize,
        nb,
        row_stride,
        out_features,
        n_tokens,
        nchunk0,
        dr0,
        dr1,
    };

    unsafe fn work_fn(chunk_idx: usize, _tid: usize, data: *const u8) {
        let work = &*(data as *const Work);
        let ichunk0 = chunk_idx % work.nchunk0;
        let ichunk1 = chunk_idx / work.nchunk0;

        let ir0_start = ichunk0 * work.dr0;
        let ir0_end = (ir0_start + work.dr0).min(work.out_features);
        let ir1_start = ichunk1 * work.dr1;
        let ir1_end = (ir1_start + work.dr1).min(work.n_tokens);

        gemm_iq4_xs_one_chunk(
            work.weight_ptr as *const u8,
            work.input_ptr as *const BlockQ8_K,
            work.output_ptr as *mut f32,
            work.nb,
            work.row_stride,
            work.out_features,
            ir0_start,
            ir0_end,
            ir1_start,
            ir1_end,
        );
    }

    unsafe {
        crate::backend::thread_pool::parallel_stealing_raw(
            n_chunks,
            n_threads,
            work_fn,
            &work as *const _ as *const u8,
        );
    }

    Ok(())
}

/// Single-threaded Q4_0 GEMM kernel
#[inline(always)]
unsafe fn gemm_q4_0_one_chunk(
    weight_ptr: *const u8,
    input_ptr: *const BlockQ8_0,
    output_ptr: *mut f32,
    nb: usize,
    row_stride: usize,
    out_features: usize,
    ir0_start: usize,
    ir0_end: usize,
    ir1_start: usize,
    ir1_end: usize,
) {
    for iir1 in (ir1_start..ir1_end).step_by(MICRO) {
        let ir1_block_end = (iir1 + MICRO).min(ir1_end);

        for iir0 in (ir0_start..ir0_end).step_by(MICRO) {
            let ir0_block_end = (iir0 + MICRO).min(ir0_end);

            for ir1 in iir1..ir1_block_end {
                let input_slice =
                    std::slice::from_raw_parts(input_ptr.add(ir1 * nb), nb);

                for ir0 in iir0..ir0_block_end {
                    let row_blocks: &[BlockQ4_0] = std::slice::from_raw_parts(
                        weight_ptr.add(ir0 * row_stride) as *const BlockQ4_0,
                        nb,
                    );
                    let result = vec_dot_q4_0_q8_0(row_blocks, input_slice);
                    *output_ptr.add(ir1 * out_features + ir0) = result;
                }
            }
        }
    }
}

/// Single-threaded IQ4_NL GEMM kernel
#[inline(always)]
unsafe fn gemm_iq4_nl_one_chunk(
    weight_ptr: *const u8,
    input_ptr: *const BlockQ8_0,
    output_ptr: *mut f32,
    nb: usize,
    row_stride: usize,
    out_features: usize,
    ir0_start: usize,
    ir0_end: usize,
    ir1_start: usize,
    ir1_end: usize,
) {
    for iir1 in (ir1_start..ir1_end).step_by(MICRO) {
        let ir1_block_end = (iir1 + MICRO).min(ir1_end);

        for iir0 in (ir0_start..ir0_end).step_by(MICRO) {
            let ir0_block_end = (iir0 + MICRO).min(ir0_end);

            for ir1 in iir1..ir1_block_end {
                let input_slice =
                    std::slice::from_raw_parts(input_ptr.add(ir1 * nb), nb);

                for ir0 in iir0..ir0_block_end {
                    let row_blocks: &[BlockIQ4NL] = std::slice::from_raw_parts(
                        weight_ptr.add(ir0 * row_stride) as *const BlockIQ4NL,
                        nb,
                    );
                    let result = vec_dot_iq4_nl_q8_0(row_blocks, input_slice);
                    *output_ptr.add(ir1 * out_features + ir0) = result;
                }
            }
        }
    }
}

/// Batched GEMV for Q4_0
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
    let nb = in_features / QK4_0;
    let row_stride = weight_stride;

    let (nchunk0, nchunk1, _chunk_size) =
        compute_chunk_params(out_features, n_tokens, n_threads);
    let n_chunks = nchunk0 * nchunk1;
    let dr0 = (out_features + nchunk0 - 1) / nchunk0;
    let dr1 = (n_tokens + nchunk1 - 1) / nchunk1;

    #[repr(C)]
    struct Work {
        weight_ptr: usize,
        input_ptr: usize,
        output_ptr: usize,
        nb: usize,
        row_stride: usize,
        out_features: usize,
        n_tokens: usize,
        nchunk0: usize,
        dr0: usize,
        dr1: usize,
    }

    let work = Work {
        weight_ptr: weight_data.as_ptr() as usize,
        input_ptr: input.as_ptr() as usize,
        output_ptr: output.as_mut_ptr() as usize,
        nb,
        row_stride,
        out_features,
        n_tokens,
        nchunk0,
        dr0,
        dr1,
    };

    unsafe fn work_fn(chunk_idx: usize, _tid: usize, data: *const u8) {
        let work = &*(data as *const Work);
        let ichunk0 = chunk_idx % work.nchunk0;
        let ichunk1 = chunk_idx / work.nchunk0;

        let ir0_start = ichunk0 * work.dr0;
        let ir0_end = (ir0_start + work.dr0).min(work.out_features);
        let ir1_start = ichunk1 * work.dr1;
        let ir1_end = (ir1_start + work.dr1).min(work.n_tokens);

        gemm_q4_0_one_chunk(
            work.weight_ptr as *const u8,
            work.input_ptr as *const BlockQ8_0,
            work.output_ptr as *mut f32,
            work.nb,
            work.row_stride,
            work.out_features,
            ir0_start,
            ir0_end,
            ir1_start,
            ir1_end,
        );
    }

    unsafe {
        crate::backend::thread_pool::parallel_stealing_raw(
            n_chunks,
            n_threads,
            work_fn,
            &work as *const _ as *const u8,
        );
    }

    Ok(())
}

/// Batched GEMV for IQ4_NL
pub fn mul_mat_iq4_nl(
    weight_data: &[u8],
    weight_stride: usize,
    input: &[BlockQ8_0],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_tokens: usize,
    n_threads: usize,
) -> Result<(), String> {
    let nb = in_features / QK4_0;
    let row_stride = weight_stride;

    let (nchunk0, nchunk1, _chunk_size) =
        compute_chunk_params(out_features, n_tokens, n_threads);
    let n_chunks = nchunk0 * nchunk1;
    let dr0 = (out_features + nchunk0 - 1) / nchunk0;
    let dr1 = (n_tokens + nchunk1 - 1) / nchunk1;

    #[repr(C)]
    struct Work {
        weight_ptr: usize,
        input_ptr: usize,
        output_ptr: usize,
        nb: usize,
        row_stride: usize,
        out_features: usize,
        n_tokens: usize,
        nchunk0: usize,
        dr0: usize,
        dr1: usize,
    }

    let work = Work {
        weight_ptr: weight_data.as_ptr() as usize,
        input_ptr: input.as_ptr() as usize,
        output_ptr: output.as_mut_ptr() as usize,
        nb,
        row_stride,
        out_features,
        n_tokens,
        nchunk0,
        dr0,
        dr1,
    };

    unsafe fn work_fn(chunk_idx: usize, _tid: usize, data: *const u8) {
        let work = &*(data as *const Work);
        let ichunk0 = chunk_idx % work.nchunk0;
        let ichunk1 = chunk_idx / work.nchunk0;

        let ir0_start = ichunk0 * work.dr0;
        let ir0_end = (ir0_start + work.dr0).min(work.out_features);
        let ir1_start = ichunk1 * work.dr1;
        let ir1_end = (ir1_start + work.dr1).min(work.n_tokens);

        gemm_iq4_nl_one_chunk(
            work.weight_ptr as *const u8,
            work.input_ptr as *const BlockQ8_0,
            work.output_ptr as *mut f32,
            work.nb,
            work.row_stride,
            work.out_features,
            ir0_start,
            ir0_end,
            ir1_start,
            ir1_end,
        );
    }

    unsafe {
        crate::backend::thread_pool::parallel_stealing_raw(
            n_chunks,
            n_threads,
            work_fn,
            &work as *const _ as *const u8,
        );
    }

    Ok(())
}

// ============================================================================
// Batch GEMM execution with single synchronization (like decode's GemvOp)
// ============================================================================

/// GEMM operation for batch execution
/// Stores all parameters needed to execute a single GEMM
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GemmOp {
    pub weight_ptr: usize,
    pub input_ptr: usize,
    pub output_ptr: usize,
    pub out_features: usize,
    pub in_features: usize,
    pub n_tokens: usize,
    pub row_stride: usize,
    pub nb: usize,
    pub quant_type: QuantType,
    pub chunk_size: usize,
    pub nchunk0: usize,
    pub nchunk1: usize,
}

impl GemmOp {
    /// Create a new GEMM operation
    pub fn new(
        weight_data: &[u8],
        weight_stride: usize,
        input: &[BlockQ8_K],
        output: &mut [f32],
        out_features: usize,
        in_features: usize,
        n_tokens: usize,
        quant_type: QuantType,
    ) -> Self {
        let nb = in_features / QK_K;
        let row_stride = if weight_stride > 0 {
            weight_stride
        } else {
            nb * match quant_type {
                QuantType::Q4_K => std::mem::size_of::<BlockQ4_K>(),
                QuantType::Q5_K => std::mem::size_of::<BlockQ5_K>(),
                QuantType::Q6_K => std::mem::size_of::<BlockQ6_K>(),
                _ => std::mem::size_of::<BlockQ5_K>(),
            }
        };

        // Use compute_chunk_params for optimal chunk sizing
        let n_threads = 8;
        let (nchunk0, nchunk1, chunk_size) =
            compute_chunk_params(out_features, n_tokens, n_threads);

        Self {
            weight_ptr: weight_data.as_ptr() as usize,
            input_ptr: input.as_ptr() as usize,
            output_ptr: output.as_mut_ptr() as usize,
            out_features,
            in_features,
            n_tokens,
            row_stride,
            nb,
            quant_type,
            chunk_size,
            nchunk0,
            nchunk1,
        }
    }

    /// Get total number of chunks for this GEMM
    pub fn n_chunks(&self) -> usize {
        self.nchunk0 * self.nchunk1
    }
}

use crate::types::QuantType;

/// Work function for a single GEMM operation
/// Takes (chunk_idx, tid, op_ptr) where op_ptr points to a single GemmOp
pub unsafe fn gemm_single_work_fn(
    chunk_idx: usize,
    tid: usize,
    op_ptr: *const u8,
) {
    let op = &*(op_ptr as *const GemmOp);
    execute_gemm_chunk(op, chunk_idx, tid);
}

/// Wrapper for passing GemmOp slice to work function
#[repr(C)]
pub struct GemmOpsPtr {
    pub ptr: *const GemmOp,
    pub len: usize,
}

/// Work function for GEMM within graph execution
/// Takes (global_chunk_idx, tid, ops_ptr) where ops_ptr points to GemmOpsPtr
pub unsafe fn gemm_graph_work_fn(
    global_chunk_idx: usize,
    tid: usize,
    ops_ptr: *const u8,
) {
    let wrapper = &*(ops_ptr as *const GemmOpsPtr);
    let ops = std::slice::from_raw_parts(wrapper.ptr, wrapper.len);

    // Linear search for small number of ops (typically 2-4)
    let len = ops.len();
    let mut chunk_offset = 0usize;

    for i in 0..len {
        let n_chunks = ops[i].n_chunks();
        if global_chunk_idx < chunk_offset + n_chunks {
            let local_chunk_idx = global_chunk_idx - chunk_offset;
            execute_gemm_chunk(&ops[i], local_chunk_idx, tid);
            return;
        }
        chunk_offset += n_chunks;
    }
}

/// Execute a single chunk of a GEMM operation with 16x16 block-tiling
/// Key optimization: weights are reused across 16 tokens in L1 cache
unsafe fn execute_gemm_chunk(op: &GemmOp, chunk_idx: usize, _tid: usize) {
    let output_ptr = op.output_ptr as *mut f32;
    let weight_ptr = op.weight_ptr as *const u8;
    let input_ptr = op.input_ptr as *const BlockQ8_K;

    // Decode 2D chunk index
    let ichunk0 = chunk_idx % op.nchunk0;
    let ichunk1 = chunk_idx / op.nchunk0;

    // Row range for this chunk (distributed across nchunk0)
    let dr0 = (op.out_features + op.nchunk0 - 1) / op.nchunk0;
    let ir0_start = ichunk0 * dr0;
    let ir0_end = (ir0_start + dr0).min(op.out_features);

    // Token range for this chunk (distributed across nchunk1)
    let dr1 = (op.n_tokens + op.nchunk1 - 1) / op.nchunk1;
    let ir1_start = ichunk1 * dr1;
    let ir1_end = (ir1_start + dr1).min(op.n_tokens);

    // 16x16 block-tiling for L1 cache reuse
    const BLK_0: usize = 16; // rows per block
    const BLK_1: usize = 16; // tokens per block

    // Temporary buffer to avoid false-sharing (16x16 = 256 elements)
    let mut tmp: [f32; BLK_0 * BLK_1] = [0.0; BLK_0 * BLK_1];

    // Outer loop: 16 tokens at a time
    let mut iir1 = ir1_start;
    while iir1 < ir1_end {
        let ir1_end_block = (iir1 + BLK_1).min(ir1_end);

        // Middle loop: 16 rows at a time
        let mut iir0 = ir0_start;
        while iir0 < ir0_end {
            let ir0_end_block = (iir0 + BLK_0).min(ir0_end);

            // Inner loop: compute 16x16 block
            // Loop order: tokens outer, rows inner
            // This allows weight prefetcher to work on consecutive rows
            for ir1 in iir1..ir1_end_block {
                let input_slice = std::slice::from_raw_parts(
                    input_ptr.add(ir1 * op.nb),
                    op.nb,
                );

                match op.quant_type {
                    QuantType::Q4_K => {
                        // Process two rows at a time for better memory bandwidth
                        let mut ir0 = iir0;
                        while ir0 + 1 < ir0_end_block {
                            // Prefetch weight rows ahead of time
                            if ir0 + 3 < ir0_end_block {
                                use std::arch::asm;
                                let prefetch_ptr =
                                    weight_ptr.add((ir0 + 2) * op.row_stride);
                                unsafe {
                                    asm!(
                                        "prfm pldl1keep, [{0}]",
                                        "prfm pldl1keep, [{0}, #64]",
                                        in(reg) prefetch_ptr,
                                        options(nomem, preserves_flags)
                                    );
                                }
                            }
                            let row0: &[BlockQ4_K] = std::slice::from_raw_parts(
                                weight_ptr.add(ir0 * op.row_stride)
                                    as *const BlockQ4_K,
                                op.nb,
                            );
                            let row1: &[BlockQ4_K] = std::slice::from_raw_parts(
                                weight_ptr.add((ir0 + 1) * op.row_stride)
                                    as *const BlockQ4_K,
                                op.nb,
                            );
                            let (r0, r1) = vec_dot_q4_k_q8_k_2rows_1input(
                                row0,
                                row1,
                                input_slice,
                            );
                            tmp[(ir1 - iir1) * BLK_0 + (ir0 - iir0)] = r0;
                            tmp[(ir1 - iir1) * BLK_0 + (ir0 + 1 - iir0)] = r1;
                            ir0 += 2;
                        }
                        if ir0 < ir0_end_block {
                            let row: &[BlockQ4_K] = std::slice::from_raw_parts(
                                weight_ptr.add(ir0 * op.row_stride)
                                    as *const BlockQ4_K,
                                op.nb,
                            );
                            tmp[(ir1 - iir1) * BLK_0 + (ir0 - iir0)] =
                                vec_dot_q4_k_q8_k(row, input_slice);
                        }
                    }
                    QuantType::Q5_K => {
                        // Process two rows at a time for better memory bandwidth
                        let mut ir0 = iir0;
                        while ir0 + 1 < ir0_end_block {
                            // Prefetch weight rows ahead of time
                            if ir0 + 3 < ir0_end_block {
                                use std::arch::asm;
                                let prefetch_ptr =
                                    weight_ptr.add((ir0 + 2) * op.row_stride);
                                unsafe {
                                    asm!(
                                        "prfm pldl1keep, [{0}]",
                                        "prfm pldl1keep, [{0}, #64]",
                                        in(reg) prefetch_ptr,
                                        options(nomem, preserves_flags)
                                    );
                                }
                            }
                            let row0: &[BlockQ5_K] = std::slice::from_raw_parts(
                                weight_ptr.add(ir0 * op.row_stride)
                                    as *const BlockQ5_K,
                                op.nb,
                            );
                            let row1: &[BlockQ5_K] = std::slice::from_raw_parts(
                                weight_ptr.add((ir0 + 1) * op.row_stride)
                                    as *const BlockQ5_K,
                                op.nb,
                            );
                            let (r0, r1) = vec_dot_q5_k_q8_k_2rows_1input(
                                row0,
                                row1,
                                input_slice,
                            );
                            tmp[(ir1 - iir1) * BLK_0 + (ir0 - iir0)] = r0;
                            tmp[(ir1 - iir1) * BLK_0 + (ir0 + 1 - iir0)] = r1;
                            ir0 += 2;
                        }
                        if ir0 < ir0_end_block {
                            let row: &[BlockQ5_K] = std::slice::from_raw_parts(
                                weight_ptr.add(ir0 * op.row_stride)
                                    as *const BlockQ5_K,
                                op.nb,
                            );
                            tmp[(ir1 - iir1) * BLK_0 + (ir0 - iir0)] =
                                vec_dot_q5_k_q8_k(row, input_slice);
                        }
                    }
                    QuantType::Q6_K => {
                        // Process two rows at a time for better memory bandwidth
                        let mut ir0 = iir0;
                        while ir0 + 1 < ir0_end_block {
                            // Prefetch weight rows ahead of time
                            if ir0 + 3 < ir0_end_block {
                                use std::arch::asm;
                                let prefetch_ptr =
                                    weight_ptr.add((ir0 + 2) * op.row_stride);
                                unsafe {
                                    asm!(
                                        "prfm pldl1keep, [{0}]",
                                        "prfm pldl1keep, [{0}, #64]",
                                        in(reg) prefetch_ptr,
                                        options(nomem, preserves_flags)
                                    );
                                }
                            }
                            let row0: &[BlockQ6_K] = std::slice::from_raw_parts(
                                weight_ptr.add(ir0 * op.row_stride)
                                    as *const BlockQ6_K,
                                op.nb,
                            );
                            let row1: &[BlockQ6_K] = std::slice::from_raw_parts(
                                weight_ptr.add((ir0 + 1) * op.row_stride)
                                    as *const BlockQ6_K,
                                op.nb,
                            );
                            let (r0, r1) = if has_mmla() {
                                vec_dot_q6_k_q8_k_2rows_1input_mmla(
                                    row0,
                                    row1,
                                    input_slice,
                                )
                            } else {
                                vec_dot_q6_k_q8_k_2rows_1input(
                                    row0,
                                    row1,
                                    input_slice,
                                )
                            };
                            tmp[(ir1 - iir1) * BLK_0 + (ir0 - iir0)] = r0;
                            tmp[(ir1 - iir1) * BLK_0 + (ir0 + 1 - iir0)] = r1;
                            ir0 += 2;
                        }
                        if ir0 < ir0_end_block {
                            let row: &[BlockQ6_K] = std::slice::from_raw_parts(
                                weight_ptr.add(ir0 * op.row_stride)
                                    as *const BlockQ6_K,
                                op.nb,
                            );
                            tmp[(ir1 - iir1) * BLK_0 + (ir0 - iir0)] =
                                vec_dot_q6_k_q8_k(row, input_slice);
                        }
                    }
                    _ => {}
                }
            }

            // Copy tmp to output
            for ir1 in iir1..ir1_end_block {
                let dst_col = output_ptr.add(ir1 * op.out_features + iir0);
                for ir0 in iir0..ir0_end_block {
                    *dst_col.add(ir0 - iir0) =
                        tmp[(ir1 - iir1) * BLK_0 + (ir0 - iir0)];
                }
            }

            iir0 += BLK_0;
        }
        iir1 += BLK_1;
    }
}

/// Convert GemmOp to GraphOp for batch execution
pub fn gemm_to_graph_op(
    ops: &Vec<GemmOp>,
) -> crate::backend::thread_pool::GraphOp {
    let total_chunks: usize = ops.iter().map(|op| op.n_chunks()).sum();
    crate::backend::thread_pool::GraphOp::new(
        total_chunks,
        gemm_graph_work_fn,
        ops as *const Vec<GemmOp> as *const u8,
    )
}

/// Execute multiple GEMM operations with single synchronization
/// Uses parallel_fixed_raw for efficient scheduling without per-op barriers
pub unsafe fn gemm_batch_parallel_safe(ops: &[GemmOp], n_threads: usize) {
    if ops.is_empty() {
        return;
    }

    // Calculate total chunks
    let total_chunks: usize = ops.iter().map(|op| op.n_chunks()).sum();

    // Convert to Vec for stable address
    let ops_vec: Vec<GemmOp> = ops.to_vec();
    let ops_ptr = &ops_vec as *const Vec<GemmOp>;

    // Use a wrapper that matches parallel_fixed_raw signature
    unsafe fn work_wrapper(
        chunk_start: usize,
        chunk_end: usize,
        _tid: usize,
        data: usize,
    ) {
        let ops = &*(data as *const Vec<GemmOp>);
        for chunk in chunk_start..chunk_end {
            // Find which op this chunk belongs to
            let mut offset = 0;
            for op in ops.iter() {
                let n_chunks = op.n_chunks();
                if chunk < offset + n_chunks {
                    let local_chunk = chunk - offset;
                    execute_gemm_chunk(op, local_chunk, _tid);
                    break;
                }
                offset += n_chunks;
            }
        }
    }

    // Execute with fixed distribution
    crate::backend::thread_pool::parallel_fixed_raw(
        total_chunks,
        n_threads,
        work_wrapper,
        ops_ptr as usize,
    );

    // Clean up
    std::mem::forget(ops_vec);
}

/// Execute multiple GEMM operations with single synchronization
pub unsafe fn gemm_batch(
    ops: &[GemmOp],
    n_threads: usize,
    executor: &crate::backend::thread_pool::GraphExecutor,
) {
    if ops.is_empty() {
        return;
    }

    // Convert to Vec for stable address
    let ops_vec: Vec<GemmOp> = ops.to_vec();
    let graph_op = crate::backend::thread_pool::GraphOp::new(
        ops_vec.iter().map(|op| op.n_chunks()).sum(),
        gemm_graph_work_fn,
        &ops_vec as *const Vec<GemmOp> as *const u8,
    );

    // Execute with barrier synchronization
    std::mem::forget(ops_vec); // Prevent drop while executor holds pointer
    executor.execute(&[graph_op]);
}

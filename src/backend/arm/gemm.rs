// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

// GEMM (batch matrix-matrix multiplication) with three-path optimization
// - batch <= 16 (narrow path): weight-centric, memory-bound case
// - batch > 16 (standard path): block-tiling for L1 cache reuse

use crate::types::{
    BlockIQ4XS, BlockQ4_0, BlockQ4_K, BlockQ5_K, BlockQ6_K, BlockQ8_0,
    BlockQ8_K, QK_K,
};

use super::vec_dot::{
    has_mmla, vec_dot_iq4_xs_q8_k, vec_dot_q4_0_q8_0, vec_dot_q4_k_q8_k,
    vec_dot_q4_k_q8_k_2rows, vec_dot_q4_k_q8_k_2rows_1input, vec_dot_q5_k_q8_k,
    vec_dot_q5_k_q8_k_2rows_1input, vec_dot_q6_k_q8_k,
    vec_dot_q6_k_q8_k_2rows_1input, vec_dot_q6_k_q8_k_2rows_1input_mmla,
};

// Block-tiling for prefill: larger blocks for better cache utilization
const BLK_0: usize = 16; // rows per block
const BLK_1: usize = 16; // tokens per block

// Tiled GEMM constants
const TILED_MICRO: usize = 16; // microtile edge
const TILED_TILE_K: usize = 256; // K dimension tile (256 elements per K block)
const TILED_TILE_ROWS: usize = 256; // Max rows in accumulator window

const QK4_0: usize = 32;

/// Batched GEMV for Q4_K matching llama.cpp's stock path strategy:
/// - prefill (n_tokens > out_features): parallelize by tokens
/// - decode (out_features > n_tokens): parallelize by rows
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

    // Select chunk size based on which dimension is larger
    // llama.cpp: chunk_size = 16, but 64 when nr0 == 1 or nr1 == 1
    let chunk_size = if out_features == 1 || n_tokens == 1 { 64 } else { 16 };

    let mut nchunk0 = (out_features + chunk_size - 1) / chunk_size;
    let mut nchunk1 = (n_tokens + chunk_size - 1) / chunk_size;

    // If chunking is poor for the number of threads, re-chunk by thread
    // This matches llama.cpp's logic exactly
    if nchunk0 * nchunk1 < n_threads * 4 {
        // Distribute thread work across the larger dimension
        if out_features > n_tokens {
            nchunk0 = n_threads;
            nchunk1 = 1;
        } else {
            nchunk0 = 1;
            nchunk1 = n_threads;
        }
    }

    let n_chunks = nchunk0 * nchunk1;

    #[repr(C)]
    struct ChunkWork {
        output_ptr: usize,
        weight_ptr: usize,
        input_ptr: usize,
        out_features: usize,
        n_tokens: usize,
        nb: usize,
        row_stride: usize,
        chunk_size: usize,
        nchunk0: usize,
        nchunk1: usize,
    }

    let work = ChunkWork {
        output_ptr: output.as_mut_ptr() as usize,
        weight_ptr: weight_data.as_ptr() as usize,
        input_ptr: input.as_ptr() as usize,
        out_features,
        n_tokens,
        nb,
        row_stride,
        chunk_size,
        nchunk0,
        nchunk1,
    };

    // Block-tiling with 16x16 blocks and tmp buffer (matching llama.cpp)
    unsafe fn chunk_work_fn(chunk_idx: usize, _tid: usize, data: *const u8) {
        let work = &*(data as *const ChunkWork);
        let output_ptr = work.output_ptr as *mut f32;
        let weight_ptr = work.weight_ptr as *const u8;
        let input_ptr = work.input_ptr as *const BlockQ8_K;

        // Decode 2D chunk index
        let ichunk0 = chunk_idx % work.nchunk0;
        let ichunk1 = chunk_idx / work.nchunk0;

        // Row range for this chunk
        let dr0 = (work.out_features + work.nchunk0 - 1) / work.nchunk0;
        let ir0_start = ichunk0 * dr0;
        let ir0_end = (ir0_start + dr0).min(work.out_features);

        // Token range for this chunk
        let dr1 = (work.n_tokens + work.nchunk1 - 1) / work.nchunk1;
        let ir1_start = ichunk1 * dr1;
        let ir1_end = (ir1_start + dr1).min(work.n_tokens);

        // Block-tiling: 16x16 blocks with tmp buffer
        const BLCK_0: usize = 16;
        const BLCK_1: usize = 16;
        let mut tmp = [0.0f32; BLCK_0 * BLCK_1];

        for iir1 in (ir1_start..ir1_end).step_by(BLCK_1) {
            let ir1_end_block = (iir1 + BLCK_1).min(ir1_end);

            for iir0 in (ir0_start..ir0_end).step_by(BLCK_0) {
                let ir0_end_block = (iir0 + BLCK_0).min(ir0_end);

                // Process 16x16 block into tmp
                for ir1 in iir1..ir1_end_block {
                    let input_slice = std::slice::from_raw_parts(
                        input_ptr.add(ir1 * work.nb),
                        work.nb,
                    );

                    for ir0 in iir0..ir0_end_block {
                        let row_blocks: &[BlockQ4_K] =
                            std::slice::from_raw_parts(
                                weight_ptr.add(ir0 * work.row_stride)
                                    as *const BlockQ4_K,
                                work.nb,
                            );
                        let result = vec_dot_q4_k_q8_k(row_blocks, input_slice);
                        tmp[(ir1 - iir1) * BLCK_0 + (ir0 - iir0)] = result;
                    }
                }

                // Copy tmp to output
                for ir1 in iir1..ir1_end_block {
                    let dst_col =
                        output_ptr.add(ir1 * work.out_features + iir0);
                    for ir0 in iir0..ir0_end_block {
                        *dst_col.add(ir0 - iir0) =
                            tmp[(ir1 - iir1) * BLCK_0 + (ir0 - iir0)];
                    }
                }
            }
        }
    }

    unsafe {
        crate::backend::thread_pool::parallel_stealing_raw(
            n_chunks,
            n_threads,
            chunk_work_fn,
            &work as *const _ as *const u8,
        );
    }

    Ok(())
}

/// Batched GEMV for Q5_K: delegates to parallel_safe version with block-tiling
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
    // Delegate to parallel_safe version which has block-tiling optimization
    mul_mat_q5_k_parallel_safe(
        weight_data,
        weight_stride,
        input,
        output,
        out_features,
        in_features,
        n_tokens,
        n_threads,
    )
}

/// Batched GEMV for Q5_K with 2-rows optimization (kept for potential future use)
#[allow(dead_code)]
fn mul_mat_q5_k_original(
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

    // Single-threaded sequential path
    if n_threads <= 1 {
        let weight_ptr = weight_data.as_ptr();
        let input_ptr = input.as_ptr();

        // For small batch (n_tokens <= TILED_MICRO), use row-wise processing
        // to maximize weight cache reuse
        if n_tokens <= TILED_MICRO {
            for row_idx in 0..out_features {
                let row_blocks: &[BlockQ5_K] = unsafe {
                    std::slice::from_raw_parts(
                        weight_ptr.add(row_idx * row_stride)
                            as *const BlockQ5_K,
                        nb,
                    )
                };
                // Compute this row for all tokens - weight stays in cache
                for token_idx in 0..n_tokens {
                    let input_slice = unsafe {
                        std::slice::from_raw_parts(
                            input_ptr.add(token_idx * nb),
                            nb,
                        )
                    };
                    output[token_idx * out_features + row_idx] =
                        vec_dot_q5_k_q8_k(row_blocks, input_slice);
                }
            }
        } else {
            // For large batch, use block-tiling for better cache locality
            for row_block in (0..out_features).step_by(BLK_0) {
                let row_end = (row_block + BLK_0).min(out_features);
                let n_rows = row_end - row_block;

                for token_block in (0..n_tokens).step_by(BLK_1) {
                    let token_end = (token_block + BLK_1).min(n_tokens);
                    let n_tokens_in_block = token_end - token_block;

                    for i in 0..n_rows {
                        let row_idx = row_block + i;
                        let row_blocks: &[BlockQ5_K] = unsafe {
                            std::slice::from_raw_parts(
                                weight_ptr.add(row_idx * row_stride)
                                    as *const BlockQ5_K,
                                nb,
                            )
                        };

                        for t in 0..n_tokens_in_block {
                            let token_idx = token_block + t;
                            let input_slice = unsafe {
                                std::slice::from_raw_parts(
                                    input_ptr.add(token_idx * nb),
                                    nb,
                                )
                            };
                            output[token_idx * out_features + row_idx] =
                                vec_dot_q5_k_q8_k(row_blocks, input_slice);
                        }
                    }
                }
            }
        }
        return Ok(());
    }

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
        // Standard path (batch > 16): 2D chunk processing
        // llama.cpp strategy: use fine-grained chunking by default
        let chunk_size = 16usize;
        let mut nchunk0 = (out_features + chunk_size - 1) / chunk_size;
        let mut nchunk1 = (n_tokens + chunk_size - 1) / chunk_size;

        // Only use one-chunk-per-thread when there aren't enough chunks
        if nchunk0 * nchunk1 < n_threads * 4 {
            if out_features > n_tokens {
                nchunk0 = n_threads;
                nchunk1 = 1;
            } else {
                nchunk0 = 1;
                nchunk1 = n_threads;
            }
        }

        let n_chunks = nchunk0 * nchunk1;

        #[repr(C)]
        struct ChunkWork {
            output_ptr: usize,
            weight_ptr: usize,
            input_ptr: usize,
            out_features: usize,
            n_tokens: usize,
            nb: usize,
            row_stride: usize,
            chunk_size: usize,
            nchunk0: usize,
        }

        let work = ChunkWork {
            output_ptr: output.as_mut_ptr() as usize,
            weight_ptr: weight_data.as_ptr() as usize,
            input_ptr: input.as_ptr() as usize,
            out_features,
            n_tokens,
            nb,
            row_stride,
            chunk_size,
            nchunk0,
        };

        unsafe fn chunk_work_fn(
            chunk_idx: usize,
            _tid: usize,
            data: *const u8,
        ) {
            let work = &*(data as *const ChunkWork);
            let output_ptr = work.output_ptr as *mut f32;
            let weight_ptr = work.weight_ptr as *const u8;
            let input_ptr = work.input_ptr as *const BlockQ8_K;

            // Decode 2D chunk index
            let ichunk0 = chunk_idx % work.nchunk0;
            let ichunk1 = chunk_idx / work.nchunk0;

            let row_start = ichunk0 * work.chunk_size;
            let row_end = (row_start + work.chunk_size).min(work.out_features);
            let n_rows = row_end - row_start;

            let token_start = ichunk1 * work.chunk_size;
            let token_end = (token_start + work.chunk_size).min(work.n_tokens);

            // Process tokens in this chunk, write directly to output
            for token_idx in token_start..token_end {
                let input_slice = std::slice::from_raw_parts(
                    input_ptr.add(token_idx * work.nb),
                    work.nb,
                );

                for i in 0..n_rows {
                    let row_blocks: &[BlockQ5_K] = std::slice::from_raw_parts(
                        weight_ptr.add((row_start + i) * work.row_stride)
                            as *const BlockQ5_K,
                        work.nb,
                    );
                    let result = vec_dot_q5_k_q8_k(row_blocks, input_slice);
                    *output_ptr
                        .add(token_idx * work.out_features + row_start + i) =
                        result;
                }
            }
        }

        unsafe {
            crate::backend::thread_pool::parallel_stealing_raw(
                n_chunks,
                n_threads,
                chunk_work_fn,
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
    let nb = in_features / QK_K;
    let row_stride = if weight_stride > 0 {
        weight_stride
    } else {
        nb * std::mem::size_of::<BlockQ6_K>()
    };

    // Single-threaded sequential path
    if n_threads <= 1 {
        for i in 0..out_features {
            let row_blocks: &[BlockQ6_K] = unsafe {
                std::slice::from_raw_parts(
                    weight_data.as_ptr().add(i * row_stride)
                        as *const BlockQ6_K,
                    nb,
                )
            };
            for t in 0..n_tokens {
                let input_slice = &input[t * nb..(t + 1) * nb];
                output[t * out_features + i] =
                    vec_dot_q6_k_q8_k(row_blocks, input_slice);
            }
        }
        return Ok(());
    }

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
        // Standard path (batch > 16): 2D chunk processing
        // llama.cpp strategy: use fine-grained chunking by default
        let chunk_size = 16usize;
        let mut nchunk0 = (out_features + chunk_size - 1) / chunk_size;
        let mut nchunk1 = (n_tokens + chunk_size - 1) / chunk_size;

        // Only use one-chunk-per-thread when there aren't enough chunks
        if nchunk0 * nchunk1 < n_threads * 4 {
            if out_features > n_tokens {
                nchunk0 = n_threads;
                nchunk1 = 1;
            } else {
                nchunk0 = 1;
                nchunk1 = n_threads;
            }
        }

        let n_chunks = nchunk0 * nchunk1;

        #[repr(C)]
        struct ChunkWork {
            output_ptr: usize,
            weight_ptr: usize,
            input_ptr: usize,
            out_features: usize,
            n_tokens: usize,
            nb: usize,
            row_stride: usize,
            chunk_size: usize,
            nchunk0: usize,
        }

        let work = ChunkWork {
            output_ptr: output.as_mut_ptr() as usize,
            weight_ptr: weight_data.as_ptr() as usize,
            input_ptr: input.as_ptr() as usize,
            out_features,
            n_tokens,
            nb,
            row_stride,
            chunk_size,
            nchunk0,
        };

        unsafe fn chunk_work_fn(
            chunk_idx: usize,
            _tid: usize,
            data: *const u8,
        ) {
            let work = &*(data as *const ChunkWork);
            let output_ptr = work.output_ptr as *mut f32;
            let weight_ptr = work.weight_ptr as *const u8;
            let input_ptr = work.input_ptr as *const BlockQ8_K;

            // Decode 2D chunk index
            let ichunk0 = chunk_idx % work.nchunk0;
            let ichunk1 = chunk_idx / work.nchunk0;

            let row_start = ichunk0 * work.chunk_size;
            let row_end = (row_start + work.chunk_size).min(work.out_features);
            let n_rows = row_end - row_start;

            let token_start = ichunk1 * work.chunk_size;
            let token_end = (token_start + work.chunk_size).min(work.n_tokens);

            // Process tokens and write directly to output
            for token_idx in token_start..token_end {
                let input_slice = std::slice::from_raw_parts(
                    input_ptr.add(token_idx * work.nb),
                    work.nb,
                );

                // Process two rows at a time for better memory bandwidth
                let mut i = 0;
                while i + 1 < n_rows {
                    let row0_blocks: &[BlockQ6_K] = std::slice::from_raw_parts(
                        weight_ptr.add((row_start + i) * work.row_stride)
                            as *const BlockQ6_K,
                        work.nb,
                    );
                    let row1_blocks: &[BlockQ6_K] = std::slice::from_raw_parts(
                        weight_ptr.add((row_start + i + 1) * work.row_stride)
                            as *const BlockQ6_K,
                        work.nb,
                    );
                    let (r0, r1) = if has_mmla() {
                        // Use MMLA (i8mm) version for better performance on M1/M2/M3
                        vec_dot_q6_k_q8_k_2rows_1input_mmla(
                            row0_blocks,
                            row1_blocks,
                            input_slice,
                        )
                    } else {
                        // Fallback to SDOT version
                        vec_dot_q6_k_q8_k_2rows_1input(
                            row0_blocks,
                            row1_blocks,
                            input_slice,
                        )
                    };
                    *output_ptr
                        .add(token_idx * work.out_features + row_start + i) =
                        r0;
                    *output_ptr.add(
                        token_idx * work.out_features + row_start + i + 1,
                    ) = r1;
                    i += 2;
                }

                if i < n_rows {
                    let row_blocks: &[BlockQ6_K] = std::slice::from_raw_parts(
                        weight_ptr.add((row_start + i) * work.row_stride)
                            as *const BlockQ6_K,
                        work.nb,
                    );
                    let result = vec_dot_q6_k_q8_k(row_blocks, input_slice);
                    *output_ptr
                        .add(token_idx * work.out_features + row_start + i) =
                        result;
                }
            }
        }

        unsafe {
            crate::backend::thread_pool::parallel_stealing_raw(
                n_chunks,
                n_threads,
                chunk_work_fn,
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
    let nb = in_features / QK_K;
    let row_stride = if weight_stride > 0 {
        weight_stride
    } else {
        nb * std::mem::size_of::<BlockIQ4XS>()
    };

    // Single-threaded sequential path
    if n_threads <= 1 {
        for i in 0..out_features {
            let row_blocks: &[BlockIQ4XS] = unsafe {
                std::slice::from_raw_parts(
                    weight_data.as_ptr().add(i * row_stride)
                        as *const BlockIQ4XS,
                    nb,
                )
            };
            for t in 0..n_tokens {
                let input_slice = &input[t * nb..(t + 1) * nb];
                output[t * out_features + i] =
                    vec_dot_iq4_xs_q8_k(row_blocks, input_slice);
            }
        }
        return Ok(());
    }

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
        // Standard path (batch > 16): 2D chunk processing
        // llama.cpp strategy: use fine-grained chunking by default
        let chunk_size = 16usize;
        let mut nchunk0 = (out_features + chunk_size - 1) / chunk_size;
        let mut nchunk1 = (n_tokens + chunk_size - 1) / chunk_size;

        // Only use one-chunk-per-thread when there aren't enough chunks
        if nchunk0 * nchunk1 < n_threads * 4 {
            if out_features > n_tokens {
                nchunk0 = n_threads;
                nchunk1 = 1;
            } else {
                nchunk0 = 1;
                nchunk1 = n_threads;
            }
        }

        let n_chunks = nchunk0 * nchunk1;

        #[repr(C)]
        struct ChunkWork {
            output_ptr: usize,
            weight_ptr: usize,
            input_ptr: usize,
            out_features: usize,
            n_tokens: usize,
            nb: usize,
            row_stride: usize,
            chunk_size: usize,
            nchunk0: usize,
        }

        let work = ChunkWork {
            output_ptr: output.as_mut_ptr() as usize,
            weight_ptr: weight_data.as_ptr() as usize,
            input_ptr: input.as_ptr() as usize,
            out_features,
            n_tokens,
            nb,
            row_stride,
            chunk_size,
            nchunk0,
        };

        unsafe fn chunk_work_fn(
            chunk_idx: usize,
            _tid: usize,
            data: *const u8,
        ) {
            let work = &*(data as *const ChunkWork);
            let output_ptr = work.output_ptr as *mut f32;
            let weight_ptr = work.weight_ptr as *const u8;
            let input_ptr = work.input_ptr as *const BlockQ8_K;

            // Decode 2D chunk index
            let ichunk0 = chunk_idx % work.nchunk0;
            let ichunk1 = chunk_idx / work.nchunk0;

            let row_start = ichunk0 * work.chunk_size;
            let row_end = (row_start + work.chunk_size).min(work.out_features);
            let n_rows = row_end - row_start;

            let token_start = ichunk1 * work.chunk_size;
            let token_end = (token_start + work.chunk_size).min(work.n_tokens);

            // Process each token, write directly to output
            for token_idx in token_start..token_end {
                let input_slice = std::slice::from_raw_parts(
                    input_ptr.add(token_idx * work.nb),
                    work.nb,
                );

                for i in 0..n_rows {
                    let row_blocks: &[BlockIQ4XS] = std::slice::from_raw_parts(
                        weight_ptr.add((row_start + i) * work.row_stride)
                            as *const BlockIQ4XS,
                        work.nb,
                    );
                    let result = vec_dot_iq4_xs_q8_k(row_blocks, input_slice);
                    *output_ptr
                        .add(token_idx * work.out_features + row_start + i) =
                        result;
                }
            }
        }

        unsafe {
            crate::backend::thread_pool::parallel_stealing_raw(
                n_chunks,
                n_threads,
                chunk_work_fn,
                &work as *const _ as *const u8,
            );
        }
    }

    Ok(())
}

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
    let nb = in_features / QK4_0;
    let row_stride = weight_stride;

    // Single-threaded sequential path
    if n_threads <= 1 {
        for i in 0..out_features {
            let row_blocks: &[BlockQ4_0] = unsafe {
                std::slice::from_raw_parts(
                    weight_data.as_ptr().add(i * row_stride)
                        as *const BlockQ4_0,
                    nb,
                )
            };
            for t in 0..n_tokens {
                let input_slice = &input[t * nb..(t + 1) * nb];
                output[t * out_features + i] =
                    vec_dot_q4_0_q8_0(row_blocks, input_slice);
            }
        }
        return Ok(());
    }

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

/// Parallel-safe GEMM for Q5_K using parallel_fixed_raw
/// Can be called concurrently from multiple threads without global pool contention
pub fn mul_mat_q5_k_parallel_safe(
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

    // Select chunk size based on which dimension is larger
    // llama.cpp: chunk_size = 16, but 64 when nr0 == 1 or nr1 == 1
    let chunk_size = if out_features == 1 || n_tokens == 1 { 64 } else { 16 };

    let mut nchunk0 = (out_features + chunk_size - 1) / chunk_size;
    let mut nchunk1 = (n_tokens + chunk_size - 1) / chunk_size;

    // If chunking is poor for the number of threads, re-chunk by thread
    // This matches llama.cpp's logic exactly
    if nchunk0 * nchunk1 < n_threads * 4 {
        // Distribute thread work across the larger dimension
        if out_features > n_tokens {
            nchunk0 = n_threads;
            nchunk1 = 1;
        } else {
            nchunk0 = 1;
            nchunk1 = n_threads;
        }
    }

    let n_chunks = nchunk0 * nchunk1;

    #[repr(C)]
    struct ChunkWork {
        output_ptr: usize,
        weight_ptr: usize,
        input_ptr: usize,
        out_features: usize,
        n_tokens: usize,
        nb: usize,
        row_stride: usize,
        chunk_size: usize,
        nchunk0: usize,
        nchunk1: usize,
    }

    let work = ChunkWork {
        output_ptr: output.as_mut_ptr() as usize,
        weight_ptr: weight_data.as_ptr() as usize,
        input_ptr: input.as_ptr() as usize,
        out_features,
        n_tokens,
        nb,
        row_stride,
        chunk_size,
        nchunk0,
        nchunk1,
    };

    // Block-tiling with 16x16 blocks and tmp buffer (matching llama.cpp)
    unsafe fn chunk_work_fn(chunk_idx: usize, _tid: usize, data: *const u8) {
        let work = &*(data as *const ChunkWork);
        let output_ptr = work.output_ptr as *mut f32;
        let weight_ptr = work.weight_ptr as *const u8;
        let input_ptr = work.input_ptr as *const BlockQ8_K;

        // Decode 2D chunk index
        let ichunk0 = chunk_idx % work.nchunk0;
        let ichunk1 = chunk_idx / work.nchunk0;

        // Row range for this chunk
        let dr0 = (work.out_features + work.nchunk0 - 1) / work.nchunk0;
        let ir0_start = ichunk0 * dr0;
        let ir0_end = (ir0_start + dr0).min(work.out_features);

        // Token range for this chunk
        let dr1 = (work.n_tokens + work.nchunk1 - 1) / work.nchunk1;
        let ir1_start = ichunk1 * dr1;
        let ir1_end = (ir1_start + dr1).min(work.n_tokens);

        // Block-tiling: 16x16 blocks with tmp buffer
        const BLCK_0: usize = 16;
        const BLCK_1: usize = 16;
        let mut tmp = [0.0f32; BLCK_0 * BLCK_1];

        for iir1 in (ir1_start..ir1_end).step_by(BLCK_1) {
            let ir1_end_block = (iir1 + BLCK_1).min(ir1_end);

            for iir0 in (ir0_start..ir0_end).step_by(BLCK_0) {
                let ir0_end_block = (iir0 + BLCK_0).min(ir0_end);

                // Process 16x16 block into tmp
                for ir1 in iir1..ir1_end_block {
                    let input_slice = std::slice::from_raw_parts(
                        input_ptr.add(ir1 * work.nb),
                        work.nb,
                    );

                    // Process two rows at a time for better memory bandwidth
                    let mut ir0 = iir0;
                    while ir0 + 1 < ir0_end_block {
                        let row0_blocks: &[BlockQ5_K] =
                            std::slice::from_raw_parts(
                                weight_ptr.add(ir0 * work.row_stride)
                                    as *const BlockQ5_K,
                                work.nb,
                            );
                        let row1_blocks: &[BlockQ5_K] =
                            std::slice::from_raw_parts(
                                weight_ptr.add((ir0 + 1) * work.row_stride)
                                    as *const BlockQ5_K,
                                work.nb,
                            );
                        let (r0, r1) = vec_dot_q5_k_q8_k_2rows_1input(
                            row0_blocks,
                            row1_blocks,
                            input_slice,
                        );
                        tmp[(ir1 - iir1) * BLCK_0 + (ir0 - iir0)] = r0;
                        tmp[(ir1 - iir1) * BLCK_0 + (ir0 + 1 - iir0)] = r1;
                        ir0 += 2;
                    }

                    // Handle remaining row
                    if ir0 < ir0_end_block {
                        let row_blocks: &[BlockQ5_K] =
                            std::slice::from_raw_parts(
                                weight_ptr.add(ir0 * work.row_stride)
                                    as *const BlockQ5_K,
                                work.nb,
                            );
                        let result = vec_dot_q5_k_q8_k(row_blocks, input_slice);
                        tmp[(ir1 - iir1) * BLCK_0 + (ir0 - iir0)] = result;
                    }
                }

                // Copy tmp to output
                for ir1 in iir1..ir1_end_block {
                    let dst_col =
                        output_ptr.add(ir1 * work.out_features + iir0);
                    for ir0 in iir0..ir0_end_block {
                        *dst_col.add(ir0 - iir0) =
                            tmp[(ir1 - iir1) * BLCK_0 + (ir0 - iir0)];
                    }
                }
            }
        }
    }

    unsafe {
        crate::backend::thread_pool::parallel_stealing_raw(
            n_chunks,
            n_threads,
            chunk_work_fn,
            &work as *const _ as *const u8,
        );
    }

    Ok(())
}

/// Parallel-safe GEMM for Q4_K using parallel_fixed_raw
/// Can be called concurrently from multiple threads without global pool contention
pub fn mul_mat_q4_k_parallel_safe(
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

    // Block tiling constants
    const BLK_0: usize = 16; // rows per block
    const BLK_1: usize = 16; // tokens per block

    // Single-threaded path
    if n_threads <= 1 {
        let weight_ptr = weight_data.as_ptr();
        let input_ptr = input.as_ptr();

        for row_block in (0..out_features).step_by(BLK_0) {
            let row_end = (row_block + BLK_0).min(out_features);
            let n_rows = row_end - row_block;

            for token_block in (0..n_tokens).step_by(BLK_1) {
                let token_end = (token_block + BLK_1).min(n_tokens);
                let n_tokens_block = token_end - token_block;

                for i in 0..n_rows {
                    let r = row_block + i;
                    let row_blocks: &[BlockQ4_K] = unsafe {
                        std::slice::from_raw_parts(
                            weight_ptr.add(r * row_stride) as *const BlockQ4_K,
                            nb,
                        )
                    };
                    for j in 0..n_tokens_block {
                        let t = token_block + j;
                        let input_slice = unsafe {
                            std::slice::from_raw_parts(
                                input_ptr.add(t * nb),
                                nb,
                            )
                        };
                        output[t * out_features + r] =
                            vec_dot_q4_k_q8_k(row_blocks, input_slice);
                    }
                }
            }
        }
        return Ok(());
    }

    // Multi-threaded path: 2D chunk processing
    // llama.cpp strategy: use fine-grained chunking by default
    let chunk_size = 16usize;
    let mut nchunk0 = (out_features + chunk_size - 1) / chunk_size;
    let mut nchunk1 = (n_tokens + chunk_size - 1) / chunk_size;

    // Only use one-chunk-per-thread when there aren't enough chunks
    if nchunk0 * nchunk1 < n_threads * 4 {
        if out_features > n_tokens {
            nchunk0 = n_threads;
            nchunk1 = 1;
        } else {
            nchunk0 = 1;
            nchunk1 = n_threads;
        }
    }

    let n_chunks = nchunk0 * nchunk1;

    #[repr(C)]
    struct ChunkWork {
        output_ptr: usize,
        weight_ptr: usize,
        input_ptr: usize,
        out_features: usize,
        n_tokens: usize,
        nb: usize,
        row_stride: usize,
        chunk_size: usize,
        nchunk0: usize,
        nchunk1: usize,
    }

    let work = ChunkWork {
        output_ptr: output.as_mut_ptr() as usize,
        weight_ptr: weight_data.as_ptr() as usize,
        input_ptr: input.as_ptr() as usize,
        out_features,
        n_tokens,
        nb,
        row_stride,
        chunk_size,
        nchunk0,
        nchunk1,
    };

    unsafe fn chunk_work_fn(
        chunk_start: usize,
        chunk_end: usize,
        _tid: usize,
        data: usize,
    ) {
        let work = &*(data as *const ChunkWork);
        let output_ptr = work.output_ptr as *mut f32;
        let weight_ptr = work.weight_ptr as *const u8;
        let input_ptr = work.input_ptr as *const BlockQ8_K;
        let chunk_size = work.chunk_size;
        let nchunk1 = work.nchunk1;

        for chunk_idx in chunk_start..chunk_end {
            let ichunk0 = chunk_idx / nchunk1;
            let ichunk1 = chunk_idx % nchunk1;
            let row_start = ichunk0 * chunk_size;
            let row_end = (row_start + chunk_size).min(work.out_features);
            let token_start = ichunk1 * chunk_size;
            let token_end = (token_start + chunk_size).min(work.n_tokens);

            for row_block in (row_start..row_end).step_by(BLK_0) {
                let rb_end = (row_block + BLK_0).min(row_end);
                let n_rows = rb_end - row_block;

                for token_block in (token_start..token_end).step_by(BLK_1) {
                    let tb_end = (token_block + BLK_1).min(token_end);
                    let n_tokens_block = tb_end - token_block;

                    for i in 0..n_rows {
                        let r = row_block + i;
                        let row_blocks: &[BlockQ4_K] =
                            std::slice::from_raw_parts(
                                weight_ptr.add(r * work.row_stride)
                                    as *const BlockQ4_K,
                                work.nb,
                            );
                        for j in 0..n_tokens_block {
                            let t = token_block + j;
                            let input_slice = std::slice::from_raw_parts(
                                input_ptr.add(t * work.nb),
                                work.nb,
                            );
                            *output_ptr.add(t * work.out_features + r) =
                                vec_dot_q4_k_q8_k(row_blocks, input_slice);
                        }
                    }
                }
            }
        }
    }

    unsafe {
        crate::backend::thread_pool::parallel_fixed_raw(
            n_chunks,
            n_threads,
            chunk_work_fn,
            &work as *const _ as usize,
        );
    }

    Ok(())
}

/// Parallel-safe GEMM for Q6_K using parallel_fixed_raw
/// Can be called concurrently from multiple threads without global pool contention
pub fn mul_mat_q6_k_parallel_safe(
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

    // Block tiling constants
    const BLK_0: usize = 16; // rows per block
    const BLK_1: usize = 16; // tokens per block

    // Single-threaded path
    if n_threads <= 1 {
        let weight_ptr = weight_data.as_ptr();
        let input_ptr = input.as_ptr();

        // Process in 16x16 blocks
        for row_block in (0..out_features).step_by(BLK_0) {
            let row_end = (row_block + BLK_0).min(out_features);
            let n_rows = row_end - row_block;

            for token_block in (0..n_tokens).step_by(BLK_1) {
                let token_end = (token_block + BLK_1).min(n_tokens);
                let n_tokens_block = token_end - token_block;

                for i in 0..n_rows {
                    let r = row_block + i;
                    let row_blocks: &[BlockQ6_K] = unsafe {
                        std::slice::from_raw_parts(
                            weight_ptr.add(r * row_stride) as *const BlockQ6_K,
                            nb,
                        )
                    };
                    for j in 0..n_tokens_block {
                        let t = token_block + j;
                        let input_slice = unsafe {
                            std::slice::from_raw_parts(
                                input_ptr.add(t * nb),
                                nb,
                            )
                        };
                        output[t * out_features + r] =
                            vec_dot_q6_k_q8_k(row_blocks, input_slice);
                    }
                }
            }
        }
        return Ok(());
    }

    // Multi-threaded path: 2D chunk processing
    // llama.cpp strategy: use fine-grained chunking by default
    let chunk_size = 16usize;
    let mut nchunk0 = (out_features + chunk_size - 1) / chunk_size;
    let mut nchunk1 = (n_tokens + chunk_size - 1) / chunk_size;

    // Only use one-chunk-per-thread when there aren't enough chunks
    if nchunk0 * nchunk1 < n_threads * 4 {
        if out_features > n_tokens {
            nchunk0 = n_threads;
            nchunk1 = 1;
        } else {
            nchunk0 = 1;
            nchunk1 = n_threads;
        }
    }

    let n_chunks = nchunk0 * nchunk1;

    #[repr(C)]
    struct ChunkWork {
        output_ptr: usize,
        weight_ptr: usize,
        input_ptr: usize,
        out_features: usize,
        n_tokens: usize,
        nb: usize,
        row_stride: usize,
        chunk_size: usize,
        nchunk0: usize,
        nchunk1: usize,
    }

    let work = ChunkWork {
        output_ptr: output.as_mut_ptr() as usize,
        weight_ptr: weight_data.as_ptr() as usize,
        input_ptr: input.as_ptr() as usize,
        out_features,
        n_tokens,
        nb,
        row_stride,
        chunk_size,
        nchunk0,
        nchunk1,
    };

    unsafe fn chunk_work_fn(
        chunk_start: usize,
        chunk_end: usize,
        _tid: usize,
        data: usize,
    ) {
        let work = &*(data as *const ChunkWork);
        let output_ptr = work.output_ptr as *mut f32;
        let weight_ptr = work.weight_ptr as *const u8;
        let input_ptr = work.input_ptr as *const BlockQ8_K;
        let chunk_size = work.chunk_size;
        let nchunk1 = work.nchunk1;

        for chunk_idx in chunk_start..chunk_end {
            // 2D decomposition: row-major ordering of chunks
            let ichunk0 = chunk_idx / nchunk1;
            let ichunk1 = chunk_idx % nchunk1;
            let row_start = ichunk0 * chunk_size;
            let row_end = (row_start + chunk_size).min(work.out_features);
            let token_start = ichunk1 * chunk_size;
            let token_end = (token_start + chunk_size).min(work.n_tokens);

            // Process in 16x16 blocks
            for row_block in (row_start..row_end).step_by(BLK_0) {
                let rb_end = (row_block + BLK_0).min(row_end);
                let n_rows = rb_end - row_block;

                for token_block in (token_start..token_end).step_by(BLK_1) {
                    let tb_end = (token_block + BLK_1).min(token_end);
                    let n_tokens_block = tb_end - token_block;

                    for i in 0..n_rows {
                        let r = row_block + i;
                        let row_blocks: &[BlockQ6_K] =
                            std::slice::from_raw_parts(
                                weight_ptr.add(r * work.row_stride)
                                    as *const BlockQ6_K,
                                work.nb,
                            );
                        for j in 0..n_tokens_block {
                            let t = token_block + j;
                            let input_slice = std::slice::from_raw_parts(
                                input_ptr.add(t * work.nb),
                                work.nb,
                            );
                            *output_ptr.add(t * work.out_features + r) =
                                vec_dot_q6_k_q8_k(row_blocks, input_slice);
                        }
                    }
                }
            }
        }
    }

    unsafe {
        crate::backend::thread_pool::parallel_fixed_raw(
            n_chunks,
            n_threads,
            chunk_work_fn,
            &work as *const _ as usize,
        );
    }

    Ok(())
}

/// Parallel-safe GEMM for IQ4_XS using parallel_fixed_raw
/// Can be called concurrently from multiple threads without global pool contention
pub fn mul_mat_iq4_xs_parallel_safe(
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

    if n_threads <= 1 {
        let weight_ptr = weight_data.as_ptr();
        let input_ptr = input.as_ptr();
        for row_idx in 0..out_features {
            let row_blocks: &[BlockIQ4XS] = unsafe {
                std::slice::from_raw_parts(
                    weight_ptr.add(row_idx * row_stride) as *const BlockIQ4XS,
                    nb,
                )
            };
            for token_idx in 0..n_tokens {
                let input_slice = unsafe {
                    std::slice::from_raw_parts(
                        input_ptr.add(token_idx * nb),
                        nb,
                    )
                };
                output[token_idx * out_features + row_idx] =
                    vec_dot_iq4_xs_q8_k(row_blocks, input_slice);
            }
        }
        return Ok(());
    }

    // 2D chunk processing
    // llama.cpp strategy: use fine-grained chunking by default
    let chunk_size = 16usize;
    let mut nchunk0 = (out_features + chunk_size - 1) / chunk_size;
    let mut nchunk1 = (n_tokens + chunk_size - 1) / chunk_size;

    // Only use one-chunk-per-thread when there aren't enough chunks
    if nchunk0 * nchunk1 < n_threads * 4 {
        if out_features > n_tokens {
            nchunk0 = n_threads;
            nchunk1 = 1;
        } else {
            nchunk0 = 1;
            nchunk1 = n_threads;
        }
    }

    let n_chunks = nchunk0 * nchunk1;

    #[repr(C)]
    struct ChunkWork {
        output_ptr: usize,
        weight_ptr: usize,
        input_ptr: usize,
        out_features: usize,
        n_tokens: usize,
        nb: usize,
        row_stride: usize,
        chunk_size: usize,
        nchunk0: usize,
        nchunk1: usize,
    }

    let work = ChunkWork {
        output_ptr: output.as_mut_ptr() as usize,
        weight_ptr: weight_data.as_ptr() as usize,
        input_ptr: input.as_ptr() as usize,
        out_features,
        n_tokens,
        nb,
        row_stride,
        chunk_size,
        nchunk0,
        nchunk1,
    };

    unsafe fn chunk_work_fn_fixed(
        chunk_start: usize,
        chunk_end: usize,
        _tid: usize,
        data: usize,
    ) {
        let work = &*(data as *const ChunkWork);
        let output_ptr = work.output_ptr as *mut f32;
        let weight_ptr = work.weight_ptr as *const u8;
        let input_ptr = work.input_ptr as *const BlockQ8_K;
        let chunk_size = work.chunk_size;
        let nchunk1 = work.nchunk1;

        for chunk_idx in chunk_start..chunk_end {
            let ichunk0 = chunk_idx / nchunk1;
            let ichunk1 = chunk_idx % nchunk1;

            let row_start = ichunk0 * chunk_size;
            let row_end = (row_start + chunk_size).min(work.out_features);
            let token_start = ichunk1 * chunk_size;
            let token_end = (token_start + chunk_size).min(work.n_tokens);

            for row in row_start..row_end {
                let row_blocks: &[BlockIQ4XS] = std::slice::from_raw_parts(
                    weight_ptr.add(row * work.row_stride) as *const BlockIQ4XS,
                    work.nb,
                );
                for t in token_start..token_end {
                    let input_slice = std::slice::from_raw_parts(
                        input_ptr.add(t * work.nb),
                        work.nb,
                    );
                    *output_ptr.add(t * work.out_features + row) =
                        vec_dot_iq4_xs_q8_k(row_blocks, input_slice);
                }
            }
        }
    }

    unsafe {
        crate::backend::thread_pool::parallel_fixed_raw(
            n_chunks,
            n_threads,
            chunk_work_fn_fixed,
            &work as *const _ as usize,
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
#[derive(Clone)]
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

        // Select chunk size based on which dimension is larger
        // llama.cpp: chunk_size = 16, but 64 when nr0 == 1 or nr1 == 1
        let n_threads = 8;
        let chunk_size =
            if out_features == 1 || n_tokens == 1 { 64 } else { 16 };
        let mut nchunk0 = (out_features + chunk_size - 1) / chunk_size;
        let mut nchunk1 = (n_tokens + chunk_size - 1) / chunk_size;

        // If chunking is poor for the number of threads, re-chunk by thread
        // This matches llama.cpp's logic exactly
        if nchunk0 * nchunk1 < n_threads * 4 {
            // Distribute thread work across the larger dimension
            if out_features > n_tokens {
                nchunk0 = n_threads;
                nchunk1 = 1;
            } else {
                nchunk0 = 1;
                nchunk1 = n_threads;
            }
        }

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

/// Work function for GEMM within graph execution (legacy, combines all ops into one)
/// Takes (global_chunk_idx, tid, ops_ptr) where global_chunk_idx is across all GEMM ops
pub unsafe fn gemm_graph_work_fn(
    global_chunk_idx: usize,
    tid: usize,
    ops_ptr: *const u8,
) {
    let ops = &*(ops_ptr as *const Vec<GemmOp>);

    // Find which GEMM op this chunk belongs to and the local chunk index
    let mut chunk_offset = 0;
    for op in ops.iter() {
        let n_chunks = op.n_chunks();
        if global_chunk_idx < chunk_offset + n_chunks {
            // This chunk belongs to this GEMM
            let local_chunk_idx = global_chunk_idx - chunk_offset;
            execute_gemm_chunk(op, local_chunk_idx, tid);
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
            // Loop order: tokens outer, rows inner - matches llama.cpp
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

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
    vec_dot_iq4_xs_q8_k, vec_dot_q4_0_q8_0, vec_dot_q4_k_q8_k,
    vec_dot_q4_k_q8_k_2rows_1input, vec_dot_q5_k_q8_k, vec_dot_q5_k_q8_k_raw,
    vec_dot_q6_k_q8_k, vec_dot_q6_k_q8_k_2rows_1input,
};

// Block-tiling for prefill: larger blocks for better cache utilization
// Match llama.cpp's 256x256 window concept where possible
const BLK_0: usize = 16; // rows per block (4x larger for better weight reuse)
const BLK_1: usize = 16; // tokens per block (4x larger for better input reuse)

// Tiled GEMM constants from llama.cpp
const TILED_MICRO: usize = 16; // microtile edge
const TILED_TILE_K: usize = 256; // K dimension tile (256 elements per K block)
const TILED_TILE_ROWS: usize = 256; // Max rows in accumulator window

const QK4_0: usize = 32;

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
    let nb = in_features / QK_K;
    let row_stride = if weight_stride > 0 {
        weight_stride
    } else {
        nb * std::mem::size_of::<BlockQ4_K>()
    };

    // Block-tiling for both single and multi-threaded
    // Key optimization: process in 16x16 tiles to maximize cache reuse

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
        // Standard path (batch > 16): use llama.cpp-style 2D chunk processing
        // Key optimization: process in 2D chunks with accumulator to reduce memory writes
        //
        // llama.cpp uses:
        // - chunk_size = 256 (dynamically adjusted)
        // - 2D decomposition: nchunk0 (out_features) x nchunk1 (n_tokens)
        // - accumulator in L2 cache to hold 256x256 results
        // - single write per chunk instead of per-token writes

        // Dynamic chunk size: start at 256, reduce if not enough chunks
        // This matches llama.cpp's strategy: ensure nchunk0 * nchunk1 >= 4 * n_threads
        let mut chunk_size = 256usize;
        let mut nchunk0 = (out_features + chunk_size - 1) / chunk_size;
        let mut nchunk1 = (n_tokens + chunk_size - 1) / chunk_size;
        while nchunk0 * nchunk1 < n_threads * 4 && chunk_size > 16 {
            chunk_size /= 2;
            nchunk0 = (out_features + chunk_size - 1) / chunk_size;
            nchunk1 = (n_tokens + chunk_size - 1) / chunk_size;
        }

        // Total number of 2D chunks
        let n_chunks = nchunk0 * nchunk1;

        // Use 2D chunk-based processing for better cache utilization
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

            // Decode 2D chunk index: chunk_idx = ichunk0 + ichunk1 * nchunk0
            let ichunk0 = chunk_idx % work.nchunk0;
            let ichunk1 = chunk_idx / work.nchunk0;

            // Row range for this chunk
            let row_start = ichunk0 * work.chunk_size;
            let row_end = (row_start + work.chunk_size).min(work.out_features);
            let n_rows = row_end - row_start;

            // Token range for this chunk
            let token_start = ichunk1 * work.chunk_size;
            let token_end = (token_start + work.chunk_size).min(work.n_tokens);

            // Process each token in this chunk, write directly to output
            for token_idx in token_start..token_end {
                let input_slice = std::slice::from_raw_parts(
                    input_ptr.add(token_idx * work.nb),
                    work.nb,
                );

                // Process rows with 2-row optimization
                let mut i = 0;
                while i + 1 < n_rows {
                    let row0_blocks: &[BlockQ4_K] = std::slice::from_raw_parts(
                        weight_ptr.add((row_start + i) * work.row_stride)
                            as *const BlockQ4_K,
                        work.nb,
                    );
                    let row1_blocks: &[BlockQ4_K] = std::slice::from_raw_parts(
                        weight_ptr.add((row_start + i + 1) * work.row_stride)
                            as *const BlockQ4_K,
                        work.nb,
                    );
                    let (r0, r1) = vec_dot_q4_k_q8_k_2rows_1input(
                        row0_blocks,
                        row1_blocks,
                        input_slice,
                    );
                    *output_ptr
                        .add(token_idx * work.out_features + row_start + i) =
                        r0;
                    *output_ptr.add(
                        token_idx * work.out_features + row_start + i + 1,
                    ) = r1;
                    i += 2;
                }

                if i < n_rows {
                    let row_blocks: &[BlockQ4_K] = std::slice::from_raw_parts(
                        weight_ptr.add((row_start + i) * work.row_stride)
                            as *const BlockQ4_K,
                        work.nb,
                    );
                    let result = vec_dot_q4_k_q8_k(row_blocks, input_slice);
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
        // Standard path (batch > 16): use llama.cpp-style 2D chunk processing
        // Dynamic chunk size: start at 256, reduce if not enough chunks
        let mut chunk_size = 256usize;
        let mut nchunk0 = (out_features + chunk_size - 1) / chunk_size;
        let mut nchunk1 = (n_tokens + chunk_size - 1) / chunk_size;
        while nchunk0 * nchunk1 < n_threads * 4 && chunk_size > 16 {
            chunk_size /= 2;
            nchunk0 = (out_features + chunk_size - 1) / chunk_size;
            nchunk1 = (n_tokens + chunk_size - 1) / chunk_size;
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
        // Standard path (batch > 16): use llama.cpp-style 2D chunk processing
        // Dynamic chunk size: start at 256, reduce if not enough chunks
        let mut chunk_size = 256usize;
        let mut nchunk0 = (out_features + chunk_size - 1) / chunk_size;
        let mut nchunk1 = (n_tokens + chunk_size - 1) / chunk_size;
        while nchunk0 * nchunk1 < n_threads * 4 && chunk_size > 16 {
            chunk_size /= 2;
            nchunk0 = (out_features + chunk_size - 1) / chunk_size;
            nchunk1 = (n_tokens + chunk_size - 1) / chunk_size;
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
                    let (r0, r1) = vec_dot_q6_k_q8_k_2rows_1input(
                        row0_blocks,
                        row1_blocks,
                        input_slice,
                    );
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
        // Standard path (batch > 16): use llama.cpp-style 2D chunk processing
        // Dynamic chunk size: start at 256, reduce if not enough chunks
        let mut chunk_size = 256usize;
        let mut nchunk0 = (out_features + chunk_size - 1) / chunk_size;
        let mut nchunk1 = (n_tokens + chunk_size - 1) / chunk_size;
        while nchunk0 * nchunk1 < n_threads * 4 && chunk_size > 16 {
            chunk_size /= 2;
            nchunk0 = (out_features + chunk_size - 1) / chunk_size;
            nchunk1 = (n_tokens + chunk_size - 1) / chunk_size;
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

    // Block tiling constants (matching llama.cpp)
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
                    let row_blocks: &[BlockQ5_K] = unsafe {
                        std::slice::from_raw_parts(
                            weight_ptr.add(r * row_stride) as *const BlockQ5_K,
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
                            vec_dot_q5_k_q8_k(row_blocks, input_slice);
                    }
                }
            }
        }
        return Ok(());
    }

    // Multi-threaded path with 2D chunk decomposition (like llama.cpp)
    let mut chunk_size = 256usize;
    let mut nchunk0 = (out_features + chunk_size - 1) / chunk_size;
    let mut nchunk1 = (n_tokens + chunk_size - 1) / chunk_size;

    // Try smaller chunk sizes to get enough chunks
    while nchunk0 * nchunk1 < n_threads * 4 && chunk_size > 16 {
        chunk_size /= 2;
        nchunk0 = (out_features + chunk_size - 1) / chunk_size;
        nchunk1 = (n_tokens + chunk_size - 1) / chunk_size;
    }

    // No fallback - error if still not enough chunks
    if nchunk0 * nchunk1 < n_threads {
        return Err(format!(
            "GEMM chunk decomposition failed: out_features={}, n_tokens={}, n_threads={}, got {} chunks (need >= {})",
            out_features,
            n_tokens,
            n_threads,
            nchunk0 * nchunk1,
            n_threads
        ));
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
        let nchunk0 = work.nchunk0;

        for chunk_idx in chunk_start..chunk_end {
            // 2D decomposition (optimized for static thread assignment)
            // Each thread gets consecutive row chunks for better cache locality
            let ichunk0 = chunk_idx / nchunk0;
            let ichunk1 = chunk_idx % nchunk0;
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
                        let row_blocks: &[BlockQ5_K] =
                            std::slice::from_raw_parts(
                                weight_ptr.add(r * work.row_stride)
                                    as *const BlockQ5_K,
                                work.nb,
                            );
                        for j in 0..n_tokens_block {
                            let t = token_block + j;
                            let input_slice = std::slice::from_raw_parts(
                                input_ptr.add(t * work.nb),
                                work.nb,
                            );
                            *output_ptr.add(t * work.out_features + r) =
                                vec_dot_q5_k_q8_k(row_blocks, input_slice);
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

    // Block tiling constants (matching llama.cpp)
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

    // Multi-threaded path with 2D chunk decomposition
    let mut chunk_size = 256usize;
    let mut nchunk0 = (out_features + chunk_size - 1) / chunk_size;
    let mut nchunk1 = (n_tokens + chunk_size - 1) / chunk_size;

    while nchunk0 * nchunk1 < n_threads * 4 && chunk_size > 16 {
        chunk_size /= 2;
        nchunk0 = (out_features + chunk_size - 1) / chunk_size;
        nchunk1 = (n_tokens + chunk_size - 1) / chunk_size;
    }

    if nchunk0 * nchunk1 < n_threads {
        return Err(format!(
            "GEMM chunk decomposition failed: out_features={}, n_tokens={}, n_threads={}, got {} chunks",
            out_features,
            n_tokens,
            n_threads,
            nchunk0 * nchunk1
        ));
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
        let nchunk0 = work.nchunk0;

        for chunk_idx in chunk_start..chunk_end {
            let ichunk0 = chunk_idx / nchunk0;
            let ichunk1 = chunk_idx % nchunk0;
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

    // Block tiling constants (matching llama.cpp)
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

    // Multi-threaded path with 2D chunk decomposition (like llama.cpp)
    let mut chunk_size = 256usize;
    let mut nchunk0 = (out_features + chunk_size - 1) / chunk_size;
    let mut nchunk1 = (n_tokens + chunk_size - 1) / chunk_size;

    // Try smaller chunk sizes to get enough chunks
    while nchunk0 * nchunk1 < n_threads * 4 && chunk_size > 16 {
        chunk_size /= 2;
        nchunk0 = (out_features + chunk_size - 1) / chunk_size;
        nchunk1 = (n_tokens + chunk_size - 1) / chunk_size;
    }

    // No fallback - error if still not enough chunks
    if nchunk0 * nchunk1 < n_threads {
        return Err(format!(
            "GEMM chunk decomposition failed: out_features={}, n_tokens={}, n_threads={}, got {} chunks (need >= {})",
            out_features,
            n_tokens,
            n_threads,
            nchunk0 * nchunk1,
            n_threads
        ));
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
        let nchunk0 = work.nchunk0;

        for chunk_idx in chunk_start..chunk_end {
            // 2D decomposition (optimized for static thread assignment)
            // Each thread gets consecutive row chunks for better cache locality
            let ichunk0 = chunk_idx / nchunk0;
            let ichunk1 = chunk_idx % nchunk0;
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
    let mut chunk_size = 256usize;
    let mut nchunk0 = (out_features + chunk_size - 1) / chunk_size;
    let mut nchunk1 = (n_tokens + chunk_size - 1) / chunk_size;
    while nchunk0 * nchunk1 < n_threads * 4 && chunk_size > 16 {
        chunk_size /= 2;
        nchunk0 = (out_features + chunk_size - 1) / chunk_size;
        nchunk1 = (n_tokens + chunk_size - 1) / chunk_size;
    }

    // No fallback - error if not enough chunks
    if nchunk0 * nchunk1 < n_threads {
        return Err(format!(
            "IQ4_XS GEMM chunk decomposition failed: out_features={}, n_tokens={}, n_threads={}, got {} chunks",
            out_features,
            n_tokens,
            n_threads,
            nchunk0 * nchunk1
        ));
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
        let nchunk0 = work.nchunk0;

        for chunk_idx in chunk_start..chunk_end {
            let ichunk0 = chunk_idx / nchunk0;
            let ichunk1 = chunk_idx % nchunk0;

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

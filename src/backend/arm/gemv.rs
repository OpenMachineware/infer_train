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

/// GEMV for Q5_K with block-tiling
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

/// GEMV for Q6_K with block-tiling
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

/// GEMV for IQ4_XS with block-tiling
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
                (vec_dot_iq4_xs_wrapper)(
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
                        (vec_dot_iq4_xs_wrapper)(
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

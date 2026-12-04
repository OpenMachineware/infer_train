// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

// Tiled GEMM with L2 cache accumulator buffer
// 256x256 tiles maximize L2 cache reuse on Apple Silicon

use crate::types::{BlockQ4_K, BlockQ5_K, BlockQ6_K, BlockQ8_K, QK_K};
use std::alloc::{Layout, alloc, dealloc};

/// Tile dimensions matching llama.cpp's tiled implementation
pub const TILE_K: usize = 256; // K dimension tile (one QK_K block)
pub const TILE_ROWS: usize = 256; // Max rows in accumulator window
pub const MICRO: usize = 16; // Microtile edge

/// Per-thread workspace for tiled GEMM
/// This is designed to fit in L2 cache (~12-16MB on M1 Pro)
pub struct TiledWorkspace {
    /// Accumulator buffer: 256x256 floats = 256KB
    /// This stays in L2 cache during computation
    acc: Box<[f32; TILE_ROWS * TILE_ROWS]>,
}

impl TiledWorkspace {
    pub fn new() -> Self {
        Self { acc: Box::new([0.0f32; TILE_ROWS * TILE_ROWS]) }
    }

    /// Clear the accumulator buffer for a new tile
    #[inline]
    pub fn clear_acc(&mut self, n_rows: usize, n_cols: usize) {
        let size = n_rows * TILE_ROWS;
        for i in 0..size.min(TILE_ROWS * TILE_ROWS) {
            self.acc[i] = 0.0;
        }
    }

    /// Get accumulator buffer
    #[inline]
    pub fn acc(&mut self) -> &mut [f32] {
        &mut self.acc[..]
    }

    /// Store accumulator results to output
    /// Results are accumulated (not overwritten)
    #[inline]
    pub unsafe fn store_to_output(
        &self,
        output: *mut f32,
        n_rows: usize,
        n_cols: usize,
        out_stride: usize, // tokens per row in output
    ) {
        for j in 0..n_cols {
            for i in 0..n_rows {
                let acc_val = self.acc[i * TILE_ROWS + j];
                let out_ptr = output.add(j * out_stride + i);
                *out_ptr += acc_val;
            }
        }
    }
}

impl Default for TiledWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

/// Global workspace pool for tiled GEMM
/// Each thread gets its own workspace to avoid contention
pub struct WorkspacePool {
    workspaces: Vec<TiledWorkspace>,
}

impl WorkspacePool {
    pub fn new(n_threads: usize) -> Self {
        let workspaces =
            (0..n_threads).map(|_| TiledWorkspace::new()).collect();
        Self { workspaces }
    }

    pub fn get(&mut self, tid: usize) -> &mut TiledWorkspace {
        &mut self.workspaces[tid]
    }
}

/// Tiled GEMM for Q5_K x Q8_K with accumulator buffer
///
/// Key optimizations:
/// 1. 256x256 accumulator stays in L2 cache
/// 2. K-dimension processed in tiles, accumulating locally
/// 3. Single write to main memory after full K processed
///
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemm_q5k_tiled(
    weight_data: &[u8],
    weight_stride: usize,
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_tokens: usize,
    workspace: &mut TiledWorkspace,
) {
    use super::vec_dot::vec_dot_q5_k_q8_k_raw;

    let nb = in_features / QK_K;
    let row_stride = if weight_stride > 0 {
        weight_stride
    } else {
        nb * std::mem::size_of::<BlockQ5_K>()
    };

    let weight_ptr = weight_data.as_ptr();
    let input_ptr = input.as_ptr() as *const u8;
    let output_ptr = output.as_mut_ptr();

    // Process in 256x256 tiles
    for iir0 in (0..out_features).step_by(TILE_ROWS) {
        let iir0_end = (iir0 + TILE_ROWS).min(out_features);
        let n_src0 = iir0_end - iir0;

        // For each token batch window
        for iir1 in (0..n_tokens).step_by(TILE_ROWS) {
            let iir1_end = (iir1 + TILE_ROWS).min(n_tokens);
            let n_src1 = iir1_end - iir1;

            // Clear accumulator for this tile
            workspace.clear_acc(n_src0, n_src1);

            // Process K dimension in 256-element tiles
            // Accumulate into workspace buffer (stays in L2 cache)
            for kblk in 0..nb {
                // Process microtiles
                for ir0 in (0..n_src0).step_by(MICRO) {
                    let ir0_end = (ir0 + MICRO).min(n_src0);
                    let n0 = ir0_end - ir0;

                    for ir1 in (0..n_src1).step_by(MICRO) {
                        let ir1_end = (ir1 + MICRO).min(n_src1);
                        let n1 = ir1_end - ir1;

                        // Compute microtile
                        let base_row = iir0 + ir0;
                        let base_token = iir1 + ir1;

                        for r in 0..n0 {
                            let row_ptr =
                                weight_ptr.add((base_row + r) * row_stride);
                            for t in 0..n1 {
                                let in_ptr = input_ptr.add(
                                    (base_token + t)
                                        * nb
                                        * std::mem::size_of::<BlockQ8_K>(),
                                );
                                let result =
                                    vec_dot_q5_k_q8_k_raw(row_ptr, in_ptr, nb);

                                // Accumulate to workspace buffer
                                let acc_idx = (ir0 + r) * TILE_ROWS + (ir1 + t);
                                workspace.acc[acc_idx] += result;
                            }
                        }
                    }
                }
            }

            // Store results from L2 accumulator to main memory
            workspace.store_to_output(
                output_ptr.add(iir0),
                n_src0,
                n_src1,
                out_features,
            );
        }
    }
}

/// Tiled GEMM for Q4_K x Q8_K
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemm_q4k_tiled(
    weight_data: &[u8],
    weight_stride: usize,
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_tokens: usize,
    workspace: &mut TiledWorkspace,
) {
    use super::vec_dot::vec_dot_q4_k_q8_k_raw;

    let nb = in_features / QK_K;
    let row_stride = if weight_stride > 0 {
        weight_stride
    } else {
        nb * std::mem::size_of::<BlockQ4_K>()
    };

    let weight_ptr = weight_data.as_ptr();
    let input_ptr = input.as_ptr() as *const u8;
    let output_ptr = output.as_mut_ptr();

    for iir0 in (0..out_features).step_by(TILE_ROWS) {
        let iir0_end = (iir0 + TILE_ROWS).min(out_features);
        let n_src0 = iir0_end - iir0;

        for iir1 in (0..n_tokens).step_by(TILE_ROWS) {
            let iir1_end = (iir1 + TILE_ROWS).min(n_tokens);
            let n_src1 = iir1_end - iir1;

            workspace.clear_acc(n_src0, n_src1);

            for kblk in 0..nb {
                for ir0 in (0..n_src0).step_by(MICRO) {
                    let ir0_end = (ir0 + MICRO).min(n_src0);
                    let n0 = ir0_end - ir0;

                    for ir1 in (0..n_src1).step_by(MICRO) {
                        let ir1_end = (ir1 + MICRO).min(n_src1);
                        let n1 = ir1_end - ir1;

                        let base_row = iir0 + ir0;
                        let base_token = iir1 + ir1;

                        for r in 0..n0 {
                            let row_ptr =
                                weight_ptr.add((base_row + r) * row_stride);
                            for t in 0..n1 {
                                let in_ptr = input_ptr.add(
                                    (base_token + t)
                                        * nb
                                        * std::mem::size_of::<BlockQ8_K>(),
                                );
                                let result =
                                    vec_dot_q4_k_q8_k_raw(row_ptr, in_ptr, nb);
                                let acc_idx = (ir0 + r) * TILE_ROWS + (ir1 + t);
                                workspace.acc[acc_idx] += result;
                            }
                        }
                    }
                }
            }

            workspace.store_to_output(
                output_ptr.add(iir0),
                n_src0,
                n_src1,
                out_features,
            );
        }
    }
}

/// Tiled GEMM for Q6_K x Q8_K
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemm_q6k_tiled(
    weight_data: &[u8],
    weight_stride: usize,
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_tokens: usize,
    workspace: &mut TiledWorkspace,
) {
    use super::vec_dot::vec_dot_q6_k_q8_k_raw;

    let nb = in_features / QK_K;
    let row_stride = if weight_stride > 0 {
        weight_stride
    } else {
        nb * std::mem::size_of::<BlockQ6_K>()
    };

    let weight_ptr = weight_data.as_ptr();
    let input_ptr = input.as_ptr() as *const u8;
    let output_ptr = output.as_mut_ptr();

    for iir0 in (0..out_features).step_by(TILE_ROWS) {
        let iir0_end = (iir0 + TILE_ROWS).min(out_features);
        let n_src0 = iir0_end - iir0;

        for iir1 in (0..n_tokens).step_by(TILE_ROWS) {
            let iir1_end = (iir1 + TILE_ROWS).min(n_tokens);
            let n_src1 = iir1_end - iir1;

            workspace.clear_acc(n_src0, n_src1);

            for kblk in 0..nb {
                for ir0 in (0..n_src0).step_by(MICRO) {
                    let ir0_end = (ir0 + MICRO).min(n_src0);
                    let n0 = ir0_end - ir0;

                    for ir1 in (0..n_src1).step_by(MICRO) {
                        let ir1_end = (ir1 + MICRO).min(n_src1);
                        let n1 = ir1_end - ir1;

                        let base_row = iir0 + ir0;
                        let base_token = iir1 + ir1;

                        for r in 0..n0 {
                            let row_ptr =
                                weight_ptr.add((base_row + r) * row_stride);
                            for t in 0..n1 {
                                let in_ptr = input_ptr.add(
                                    (base_token + t)
                                        * nb
                                        * std::mem::size_of::<BlockQ8_K>(),
                                );
                                let result =
                                    vec_dot_q6_k_q8_k_raw(row_ptr, in_ptr, nb);
                                let acc_idx = (ir0 + r) * TILE_ROWS + (ir1 + t);
                                workspace.acc[acc_idx] += result;
                            }
                        }
                    }
                }
            }

            workspace.store_to_output(
                output_ptr.add(iir0),
                n_src0,
                n_src1,
                out_features,
            );
        }
    }
}

/// Parallel tiled GEMM with per-thread workspaces
/// Uses the thread pool work-stealing mechanism
pub unsafe fn gemm_tiled_parallel(
    weight_data: &[u8],
    weight_stride: usize,
    input: &[BlockQ8_K],
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_tokens: usize,
    n_threads: usize,
    quant_type: crate::types::QuantType,
) {
    if n_threads <= 1 {
        let mut workspace = TiledWorkspace::new();
        match quant_type {
            crate::types::QuantType::Q4_K => {
                gemm_q4k_tiled(
                    weight_data,
                    weight_stride,
                    input,
                    output,
                    out_features,
                    in_features,
                    n_tokens,
                    &mut workspace,
                );
            }
            crate::types::QuantType::Q5_K => {
                gemm_q5k_tiled(
                    weight_data,
                    weight_stride,
                    input,
                    output,
                    out_features,
                    in_features,
                    n_tokens,
                    &mut workspace,
                );
            }
            crate::types::QuantType::Q6_K => {
                gemm_q6k_tiled(
                    weight_data,
                    weight_stride,
                    input,
                    output,
                    out_features,
                    in_features,
                    n_tokens,
                    &mut workspace,
                );
            }
            _ => panic!("Unsupported quant type for tiled GEMM"),
        }
        return;
    }

    // Split row dimension across threads using work stealing
    let chunk_size = TILE_ROWS.min(out_features);
    let n_chunks = (out_features + chunk_size - 1) / chunk_size;

    #[repr(C)]
    struct TiledWork {
        weight_ptr: *const u8,
        weight_stride: usize,
        input_ptr: *const BlockQ8_K,
        output_ptr: *mut f32,
        out_features: usize,
        in_features: usize,
        n_tokens: usize,
        chunk_size: usize,
        quant_type: crate::types::QuantType,
    }

    unsafe fn tiled_work_fn(chunk_idx: usize, _tid: usize, data: *const u8) {
        let work = &*(data as *const TiledWork);
        let mut workspace = TiledWorkspace::new();

        let row_start = chunk_idx * work.chunk_size;
        let row_end = (row_start + work.chunk_size).min(work.out_features);
        let n_rows = row_end - row_start;

        if n_rows == 0 {
            return;
        }

        let nb = work.in_features / QK_K;
        let row_offset = row_start * work.weight_stride;

        let weight_ptr = work.weight_ptr.add(row_offset);
        let output_ptr = work.output_ptr.add(row_start);

        match work.quant_type {
            crate::types::QuantType::Q4_K => {
                gemm_q4k_tiled(
                    std::slice::from_raw_parts(
                        weight_ptr,
                        n_rows * work.weight_stride
                            + nb * std::mem::size_of::<BlockQ4_K>(),
                    ),
                    work.weight_stride,
                    std::slice::from_raw_parts(
                        work.input_ptr,
                        work.n_tokens * nb,
                    ),
                    std::slice::from_raw_parts_mut(
                        output_ptr,
                        work.n_tokens * work.out_features - row_start,
                    ),
                    n_rows,
                    work.in_features,
                    work.n_tokens,
                    &mut workspace,
                );
            }
            crate::types::QuantType::Q5_K => {
                gemm_q5k_tiled(
                    std::slice::from_raw_parts(
                        weight_ptr,
                        n_rows * work.weight_stride
                            + nb * std::mem::size_of::<BlockQ5_K>(),
                    ),
                    work.weight_stride,
                    std::slice::from_raw_parts(
                        work.input_ptr,
                        work.n_tokens * nb,
                    ),
                    std::slice::from_raw_parts_mut(
                        output_ptr,
                        work.n_tokens * work.out_features - row_start,
                    ),
                    n_rows,
                    work.in_features,
                    work.n_tokens,
                    &mut workspace,
                );
            }
            crate::types::QuantType::Q6_K => {
                gemm_q6k_tiled(
                    std::slice::from_raw_parts(
                        weight_ptr,
                        n_rows * work.weight_stride
                            + nb * std::mem::size_of::<BlockQ6_K>(),
                    ),
                    work.weight_stride,
                    std::slice::from_raw_parts(
                        work.input_ptr,
                        work.n_tokens * nb,
                    ),
                    std::slice::from_raw_parts_mut(
                        output_ptr,
                        work.n_tokens * work.out_features - row_start,
                    ),
                    n_rows,
                    work.in_features,
                    work.n_tokens,
                    &mut workspace,
                );
            }
            _ => {}
        }
    }

    let work = TiledWork {
        weight_ptr: weight_data.as_ptr(),
        weight_stride,
        input_ptr: input.as_ptr(),
        output_ptr: output.as_mut_ptr(),
        out_features,
        in_features,
        n_tokens,
        chunk_size,
        quant_type,
    };

    crate::backend::thread_pool::parallel_stealing_raw(
        n_chunks,
        n_threads,
        tiled_work_fn,
        &work as *const _ as *const u8,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_workspace_size() {
        // Workspace should be 256KB for accumulator
        let workspace = TiledWorkspace::new();
        let acc_size = std::mem::size_of_val(&*workspace.acc);
        assert_eq!(acc_size, 256 * 1024, "Accumulator should be 256KB");
    }

    #[test]
    fn test_workspace_clear() {
        let mut workspace = TiledWorkspace::new();
        workspace.acc[0] = 1.0;
        workspace.acc[255] = 2.0;
        workspace.clear_acc(1, 1);
        assert_eq!(workspace.acc[0], 0.0);
    }
}

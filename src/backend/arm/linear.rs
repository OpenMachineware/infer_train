// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

// Linear layer (GEMV) operations for CPU inference

use crate::backend::arm::{gemm, gemv, quant, vec_dot};
use crate::types::{BlockQ8_0, BlockQ8_K, QK_K, QK4_0, QK8_0, QuantType};

/// Linear layer with F32 input using pre-allocated quantization buffer
/// Avoids memory allocation in hot path
pub fn linear_f32_with_buf(
    input: &[f32],
    weight_data: &[u8],
    weight_type: QuantType,
    weight_stride: usize,
    output: &mut [f32],
    n_threads: usize,
    quant_buf_q8k: &mut Vec<BlockQ8_K>,
) -> Result<(), String> {
    let in_features = input.len();
    let out_features = output.len();

    match weight_type {
        QuantType::F16 => {
            let stride_f16 = weight_stride / 2;
            for i in 0..out_features {
                let col_offset = i * stride_f16;
                let mut sum = 0.0f32;
                for j in 0..in_features {
                    let f16_val = half::f16::from_le_bytes([
                        weight_data[(col_offset + j) * 2],
                        weight_data[(col_offset + j) * 2 + 1],
                    ]);
                    sum += f16_val.to_f32() * input[j];
                }
                output[i] = sum;
            }
        }
        QuantType::Q6_K => {
            let nb = (in_features + QK_K - 1) / QK_K;
            // Resize buffer if needed
            if quant_buf_q8k.len() < nb {
                quant_buf_q8k.resize(nb, unsafe { std::mem::zeroed() });
            }
            quant::quantize_q8_k(input, &mut quant_buf_q8k[..nb]);
            unsafe {
                gemv::gemv_q6_k_transposed(
                    weight_data,
                    weight_stride,
                    &quant_buf_q8k[..nb],
                    output,
                    out_features,
                    in_features,
                    n_threads,
                );
            }
        }
        QuantType::Q5_K => {
            let nb = (in_features + QK_K - 1) / QK_K;
            if quant_buf_q8k.len() < nb {
                quant_buf_q8k.resize(nb, unsafe { std::mem::zeroed() });
            }
            quant::quantize_q8_k(input, &mut quant_buf_q8k[..nb]);
            unsafe {
                gemv::gemv_q5_k_transposed(
                    weight_data,
                    weight_stride,
                    &quant_buf_q8k[..nb],
                    output,
                    out_features,
                    in_features,
                    n_threads,
                );
            }
        }
        QuantType::Q4_K => {
            let nb = (in_features + QK_K - 1) / QK_K;
            if quant_buf_q8k.len() < nb {
                quant_buf_q8k.resize(nb, unsafe { std::mem::zeroed() });
            }
            quant::quantize_q8_k(input, &mut quant_buf_q8k[..nb]);
            unsafe {
                gemv::gemv_q4_k_transposed(
                    weight_data,
                    weight_stride,
                    &quant_buf_q8k[..nb],
                    output,
                    out_features,
                    in_features,
                    n_threads,
                );
            }
        }
        QuantType::Q4_0 | QuantType::IQ4_NL | QuantType::Q8_0 => {
            // Q4_0/IQ4_NL/Q8_0 rarely used, fall back to allocating version
            return linear_f32(
                input,
                weight_data,
                weight_type,
                weight_stride,
                output,
                n_threads,
            );
        }
        _ => {
            return Err(format!("Unsupported weight type: {:?}", weight_type));
        }
    }
    Ok(())
}

/// Linear layer with F32 input (quantizes internally)
pub fn linear_f32(
    input: &[f32],
    weight_data: &[u8],
    weight_type: QuantType,
    weight_stride: usize,
    output: &mut [f32],
    n_threads: usize,
) -> Result<(), String> {
    let in_features = input.len();
    let out_features = output.len();

    match weight_type {
        QuantType::F16 => {
            let stride_f16 = weight_stride / 2;
            for i in 0..out_features {
                let col_offset = i * stride_f16;
                let mut sum = 0.0f32;
                for j in 0..in_features {
                    let f16_val = half::f16::from_le_bytes([
                        weight_data[(col_offset + j) * 2],
                        weight_data[(col_offset + j) * 2 + 1],
                    ]);
                    sum += f16_val.to_f32() * input[j];
                }
                output[i] = sum;
            }
        }
        QuantType::Q6_K => {
            let nb = (in_features + QK_K - 1) / QK_K;
            let mut input_q8k: Vec<BlockQ8_K> =
                vec![unsafe { std::mem::zeroed() }; nb];
            quant::quantize_q8_k(input, &mut input_q8k);
            unsafe {
                gemv::gemv_q6_k_transposed(
                    weight_data,
                    weight_stride,
                    &input_q8k,
                    output,
                    out_features,
                    in_features,
                    n_threads,
                );
            }
        }
        QuantType::Q5_K => {
            let nb = (in_features + QK_K - 1) / QK_K;
            let mut input_q8k: Vec<BlockQ8_K> =
                vec![unsafe { std::mem::zeroed() }; nb];
            quant::quantize_q8_k(input, &mut input_q8k);
            unsafe {
                gemv::gemv_q5_k_transposed(
                    weight_data,
                    weight_stride,
                    &input_q8k,
                    output,
                    out_features,
                    in_features,
                    n_threads,
                );
            }
        }
        QuantType::Q4_K => {
            let nb = (in_features + QK_K - 1) / QK_K;
            let mut input_q8k: Vec<BlockQ8_K> =
                vec![unsafe { std::mem::zeroed() }; nb];
            quant::quantize_q8_k(input, &mut input_q8k);
            unsafe {
                gemv::gemv_q4_k_transposed(
                    weight_data,
                    weight_stride,
                    &input_q8k,
                    output,
                    out_features,
                    in_features,
                    n_threads,
                );
            }
        }
        QuantType::Q4_0 => {
            let nb = (in_features + QK4_0 - 1) / QK4_0;
            let mut input_q80: Vec<BlockQ8_0> =
                vec![BlockQ8_0 { d: 0, qs: [0; QK8_0] }; nb];
            quant::quantize_q8_0(input, &mut input_q80);
            unsafe {
                gemv::gemv_q4_0_transposed(
                    weight_data,
                    weight_stride,
                    &input_q80,
                    output,
                    out_features,
                    in_features,
                    n_threads,
                );
            }
        }
        QuantType::IQ4_NL => {
            let nb = (in_features + QK4_0 - 1) / QK4_0;
            let mut input_q80: Vec<BlockQ8_0> =
                vec![BlockQ8_0 { d: 0, qs: [0; QK8_0] }; nb];
            quant::quantize_q8_0(input, &mut input_q80);
            unsafe {
                gemv::gemv_iq4_nl_transposed(
                    weight_data,
                    weight_stride,
                    &input_q80,
                    output,
                    out_features,
                    in_features,
                    n_threads,
                );
            }
        }
        QuantType::Q8_0 => {
            let nb = (in_features + QK8_0 - 1) / QK8_0;
            let mut input_q80: Vec<BlockQ8_0> =
                vec![BlockQ8_0 { d: 0, qs: [0; QK8_0] }; nb];
            quant::quantize_q8_0(input, &mut input_q80);
            for i in 0..out_features {
                let col_offset = i * weight_stride;
                let col_blocks: &[BlockQ8_0] = unsafe {
                    std::slice::from_raw_parts(
                        weight_data.as_ptr().add(col_offset)
                            as *const BlockQ8_0,
                        nb,
                    )
                };
                output[i] = vec_dot::vec_dot_q8_0(col_blocks, &input_q80);
            }
        }
        _ => {
            return Err(format!(
                "Unsupported quantization type for linear_f32: {:?}",
                weight_type
            ));
        }
    }

    Ok(())
}

/// Linear layer with pre-quantized Q8_0 input
pub fn linear_q8_0(
    input: &[BlockQ8_0],
    in_features: usize,
    weight_data: &[u8],
    weight_type: QuantType,
    weight_stride: usize,
    output: &mut [f32],
    n_threads: usize,
) -> Result<(), String> {
    let out_features = output.len();

    match weight_type {
        QuantType::Q4_0 => unsafe {
            gemv::gemv_q4_0_transposed(
                weight_data,
                weight_stride,
                input,
                output,
                out_features,
                in_features,
                n_threads,
            );
        },
        QuantType::IQ4_NL => unsafe {
            gemv::gemv_iq4_nl_transposed(
                weight_data,
                weight_stride,
                input,
                output,
                out_features,
                in_features,
                n_threads,
            );
        },
        QuantType::Q8_0 => {
            let nb = (in_features + QK8_0 - 1) / QK8_0;
            for i in 0..out_features {
                let col_offset = i * weight_stride;
                let col_blocks: &[BlockQ8_0] = unsafe {
                    std::slice::from_raw_parts(
                        weight_data.as_ptr().add(col_offset)
                            as *const BlockQ8_0,
                        nb,
                    )
                };
                output[i] = vec_dot::vec_dot_q8_0(col_blocks, input);
            }
        }
        _ => {
            return Err(format!(
                "Unsupported quantization type for linear_q8_0: {:?}",
                weight_type
            ));
        }
    }

    Ok(())
}

/// Linear layer with pre-quantized Q8_K input
pub fn linear_q8_k(
    input: &[BlockQ8_K],
    in_features: usize,
    weight_data: &[u8],
    weight_type: QuantType,
    weight_stride: usize,
    output: &mut [f32],
    n_threads: usize,
) -> Result<(), String> {
    let out_features = output.len();

    match weight_type {
        QuantType::Q6_K => unsafe {
            gemv::gemv_q6_k_transposed(
                weight_data,
                weight_stride,
                input,
                output,
                out_features,
                in_features,
                n_threads,
            );
        },
        QuantType::Q5_K => unsafe {
            gemv::gemv_q5_k_transposed(
                weight_data,
                weight_stride,
                input,
                output,
                out_features,
                in_features,
                n_threads,
            );
        },
        QuantType::Q4_K => unsafe {
            gemv::gemv_q4_k_transposed(
                weight_data,
                weight_stride,
                input,
                output,
                out_features,
                in_features,
                n_threads,
            );
        },
        QuantType::IQ4_XS => unsafe {
            gemv::gemv_iq4_xs_transposed(
                weight_data,
                weight_stride,
                input,
                output,
                out_features,
                in_features,
                n_threads,
            );
        },
        _ => {
            return Err(format!(
                "Unsupported quantization type for linear_q8_k: {:?}",
                weight_type
            ));
        }
    }

    Ok(())
}

/// Batch linear layer with pre-quantized Q8_K input
pub fn linear_q8_k_batch(
    input: &[BlockQ8_K],
    weight_data: &[u8],
    weight_type: QuantType,
    weight_stride: usize,
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_tokens: usize,
    n_threads: usize,
) -> Result<(), String> {
    match weight_type {
        QuantType::Q5_K => {
            gemm::mul_mat_q5_k(
                weight_data,
                weight_stride,
                input,
                output,
                out_features,
                in_features,
                n_tokens,
                n_threads,
            )?;
        }
        QuantType::Q6_K => {
            gemm::mul_mat_q6_k(
                weight_data,
                weight_stride,
                input,
                output,
                out_features,
                in_features,
                n_tokens,
                n_threads,
            )?;
        }
        QuantType::Q4_K => {
            gemm::mul_mat_q4_k(
                weight_data,
                weight_stride,
                input,
                output,
                out_features,
                in_features,
                n_tokens,
                n_threads,
            )?;
        }
        QuantType::IQ4_XS => {
            gemm::mul_mat_iq4_xs(
                weight_data,
                weight_stride,
                input,
                output,
                out_features,
                in_features,
                n_tokens,
                n_threads,
            )?;
        }
        _ => {
            return Err(format!(
                "Unsupported quantization type for linear_q8_k_batch: {:?}",
                weight_type
            ));
        }
    }

    Ok(())
}

/// Batch linear layer with pre-quantized Q8_0 input
pub fn linear_q8_0_batch(
    input: &[BlockQ8_0],
    weight_data: &[u8],
    weight_stride: usize,
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_tokens: usize,
    n_threads: usize,
) -> Result<(), String> {
    gemm::mul_mat_q4_0(
        weight_data,
        weight_stride,
        input,
        output,
        out_features,
        in_features,
        n_tokens,
        n_threads,
    )?;
    Ok(())
}

/// Batch linear layer with F32 input (quantizes internally)
pub fn linear_f32_batch(
    input: &[f32],
    weight_data: &[u8],
    weight_type: QuantType,
    weight_stride: usize,
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_tokens: usize,
    n_threads: usize,
    quant_buf_q8_0: &mut Vec<BlockQ8_0>,
    quant_buf_q8_k: &mut Vec<BlockQ8_K>,
) -> Result<(), String> {
    match weight_type {
        QuantType::F16 => {
            let stride_f16 = weight_stride / 2;
            for token_idx in 0..n_tokens {
                let in_start = token_idx * in_features;
                let out_start = token_idx * out_features;
                for i in 0..out_features {
                    let col_offset = i * stride_f16;
                    let mut sum = 0.0f32;
                    for j in 0..in_features {
                        let f16_val = half::f16::from_le_bytes([
                            weight_data[(col_offset + j) * 2],
                            weight_data[(col_offset + j) * 2 + 1],
                        ]);
                        sum += f16_val.to_f32() * input[in_start + j];
                    }
                    output[out_start + i] = sum;
                }
            }
        }
        QuantType::Q5_K | QuantType::Q6_K | QuantType::Q4_K => {
            let nb_per_token = (in_features + QK_K - 1) / QK_K;
            quant_buf_q8_k
                .resize(n_tokens * nb_per_token, unsafe { std::mem::zeroed() });

            // Parallel quantization using persistent thread pool
            if n_threads > 1 && n_tokens >= n_threads {
                #[repr(C)]
                struct QuantWorkQ8K {
                    input_ptr: usize,
                    buf_ptr: usize,
                    in_feat: usize,
                    nb: usize,
                }

                let work = QuantWorkQ8K {
                    input_ptr: input.as_ptr() as usize,
                    buf_ptr: quant_buf_q8_k.as_mut_ptr() as usize,
                    in_feat: in_features,
                    nb: nb_per_token,
                };

                unsafe fn quant_work_fn(
                    token_idx: usize,
                    _tid: usize,
                    data: *const u8,
                ) {
                    let work = &*(data as *const QuantWorkQ8K);
                    let input_slice = std::slice::from_raw_parts(
                        (work.input_ptr as *const f32)
                            .add(token_idx * work.in_feat),
                        work.in_feat,
                    );
                    let buf_slice = std::slice::from_raw_parts_mut(
                        (work.buf_ptr as *mut BlockQ8_K)
                            .add(token_idx * work.nb),
                        work.nb,
                    );
                    quant::quantize_q8_k(input_slice, buf_slice);
                }

                unsafe {
                    crate::backend::thread_pool::parallel_stealing_raw(
                        n_tokens,
                        n_threads,
                        quant_work_fn,
                        &work as *const _ as *const u8,
                    );
                }
            } else {
                // Sequential fallback for small batches
                for token_idx in 0..n_tokens {
                    let in_start = token_idx * in_features;
                    let out_start = token_idx * nb_per_token;
                    quant::quantize_q8_k(
                        &input[in_start..in_start + in_features],
                        &mut quant_buf_q8_k
                            [out_start..out_start + nb_per_token],
                    );
                }
            }

            match weight_type {
                QuantType::Q5_K => {
                    gemm::mul_mat_q5_k(
                        weight_data,
                        weight_stride,
                        quant_buf_q8_k,
                        output,
                        out_features,
                        in_features,
                        n_tokens,
                        n_threads,
                    )?;
                }
                QuantType::Q6_K => {
                    gemm::mul_mat_q6_k(
                        weight_data,
                        weight_stride,
                        quant_buf_q8_k,
                        output,
                        out_features,
                        in_features,
                        n_tokens,
                        n_threads,
                    )?;
                }
                QuantType::Q4_K => {
                    gemm::mul_mat_q4_k(
                        weight_data,
                        weight_stride,
                        quant_buf_q8_k,
                        output,
                        out_features,
                        in_features,
                        n_tokens,
                        n_threads,
                    )?;
                }
                _ => unreachable!(),
            }
        }
        QuantType::Q4_0 | QuantType::IQ4_NL | QuantType::Q8_0 => {
            let nb_per_token = (in_features + QK8_0 - 1) / QK8_0;
            quant_buf_q8_0.resize(
                n_tokens * nb_per_token,
                BlockQ8_0 { d: 0, qs: [0; QK8_0] },
            );

            // Parallel quantization using persistent thread pool
            if n_threads > 1 && n_tokens >= n_threads {
                #[repr(C)]
                struct QuantWork {
                    input_ptr: usize,
                    buf_ptr: usize,
                    in_feat: usize,
                    nb: usize,
                }

                let work = QuantWork {
                    input_ptr: input.as_ptr() as usize,
                    buf_ptr: quant_buf_q8_0.as_mut_ptr() as usize,
                    in_feat: in_features,
                    nb: nb_per_token,
                };

                unsafe fn quant_work_fn(
                    token_idx: usize,
                    _tid: usize,
                    data: *const u8,
                ) {
                    let work = &*(data as *const QuantWork);
                    let input_slice = std::slice::from_raw_parts(
                        (work.input_ptr as *const f32)
                            .add(token_idx * work.in_feat),
                        work.in_feat,
                    );
                    let buf_slice = std::slice::from_raw_parts_mut(
                        (work.buf_ptr as *mut BlockQ8_0)
                            .add(token_idx * work.nb),
                        work.nb,
                    );
                    quant::quantize_q8_0(input_slice, buf_slice);
                }

                unsafe {
                    crate::backend::thread_pool::parallel_stealing_raw(
                        n_tokens,
                        n_threads,
                        quant_work_fn,
                        &work as *const _ as *const u8,
                    );
                }
            } else {
                // Sequential fallback
                for token_idx in 0..n_tokens {
                    let in_start = token_idx * in_features;
                    let out_start = token_idx * nb_per_token;
                    quant::quantize_q8_0(
                        &input[in_start..in_start + in_features],
                        &mut quant_buf_q8_0
                            [out_start..out_start + nb_per_token],
                    );
                }
            }

            match weight_type {
                QuantType::Q4_0 => {
                    gemm::mul_mat_q4_0(
                        weight_data,
                        weight_stride,
                        quant_buf_q8_0,
                        output,
                        out_features,
                        in_features,
                        n_tokens,
                        n_threads,
                    )?;
                }
                QuantType::IQ4_NL => {
                    gemm::mul_mat_iq4_nl(
                        weight_data,
                        weight_stride,
                        quant_buf_q8_0,
                        output,
                        out_features,
                        in_features,
                        n_tokens,
                        n_threads,
                    )?;
                }
                QuantType::Q8_0 => {
                    // Q8_0 weights - simple dot product
                    for t in 0..n_tokens {
                        let token_input = &quant_buf_q8_0
                            [t * nb_per_token..(t + 1) * nb_per_token];
                        for o in 0..out_features {
                            let col_offset = o * weight_stride;
                            let col_blocks: &[BlockQ8_0] = unsafe {
                                std::slice::from_raw_parts(
                                    weight_data.as_ptr().add(col_offset)
                                        as *const BlockQ8_0,
                                    nb_per_token,
                                )
                            };
                            output[t * out_features + o] =
                                vec_dot::vec_dot_q8_0(col_blocks, token_input);
                        }
                    }
                }
                _ => unreachable!(),
            }
        }
        _ => {
            return Err(format!(
                "Unsupported weight type for linear_f32_batch: {:?}",
                weight_type
            ));
        }
    }

    Ok(())
}

/// Fused linear layer with F32 input - quantizes and computes GEMM in one parallel dispatch
/// Uses two-phase barrier to avoid redundant quantization
/// Phase 1: Parallel quantization of all tokens
/// Phase 2: Parallel GEMM computation
pub fn linear_f32_batch_fused(
    input: &[f32],
    weight_data: &[u8],
    weight_type: QuantType,
    weight_stride: usize,
    output: &mut [f32],
    out_features: usize,
    in_features: usize,
    n_tokens: usize,
    n_threads: usize,
    quant_buf_q8_k: &mut Vec<BlockQ8_K>,
) -> Result<(), String> {
    let nb = in_features / QK_K;
    quant_buf_q8_k.resize(n_tokens * nb, unsafe { std::mem::zeroed() });

    // Two-phase work structure
    #[repr(C)]
    struct TwoPhaseWork {
        input_ptr: usize,
        quant_buf_ptr: usize,
        weight_ptr: usize,
        output_ptr: usize,
        out_features: usize,
        in_features: usize,
        nb: usize,
        row_stride: usize,
        n_tokens: usize,
        n_threads: usize,
        // Barrier for phase sync
        phase: std::sync::atomic::AtomicI32,
        completed_quant: std::sync::atomic::AtomicI32,
    }

    unsafe fn two_phase_work_fn(
        _chunk_start: usize,
        _chunk_end: usize,
        tid: usize,
        data: usize,
    ) {
        let work = &*(data as *const TwoPhaseWork);

        // Phase 1: Quantize tokens assigned to this thread
        let tokens_per_thread =
            (work.n_tokens + work.n_threads - 1) / work.n_threads;
        let token_start = tid * tokens_per_thread;
        let token_end = (token_start + tokens_per_thread).min(work.n_tokens);

        for t in token_start..token_end {
            let input_slice = std::slice::from_raw_parts(
                (work.input_ptr as *const f32).add(t * work.in_features),
                work.in_features,
            );
            let quant_slice = std::slice::from_raw_parts_mut(
                (work.quant_buf_ptr as *mut BlockQ8_K).add(t * work.nb),
                work.nb,
            );
            quant::quantize_q8_k(input_slice, quant_slice);
        }

        // Barrier: wait for all threads to finish quantization
        let completed = work
            .completed_quant
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if completed == (work.n_threads - 1) as i32 {
            // Last thread to arrive - signal phase 2
            work.phase.store(1, std::sync::atomic::Ordering::SeqCst);
        } else {
            // Spin wait for phase 2
            while work.phase.load(std::sync::atomic::Ordering::SeqCst) == 0 {
                std::hint::spin_loop();
            }
        }

        // Phase 2: GEMM computation with work stealing
        let quant_input = std::slice::from_raw_parts(
            work.quant_buf_ptr as *const BlockQ8_K,
            work.n_tokens * work.nb,
        );

        let chunk_size = 16usize;
        let nchunk0 = (work.out_features + chunk_size - 1) / chunk_size;
        let nchunk1 = (work.n_tokens + chunk_size - 1) / chunk_size;

        // Use atomic counter for work stealing
        static CHUNK_COUNTER: std::sync::atomic::AtomicUsize =
            std::sync::atomic::AtomicUsize::new(0);
        CHUNK_COUNTER.store(0, std::sync::atomic::Ordering::SeqCst);

        let total_chunks = nchunk0 * nchunk1;
        loop {
            let chunk_idx =
                CHUNK_COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if chunk_idx >= total_chunks {
                break;
            }

            let ichunk0 = chunk_idx / nchunk1;
            let ichunk1 = chunk_idx % nchunk1;

            let row_start = ichunk0 * chunk_size;
            let row_end = (row_start + chunk_size).min(work.out_features);

            let token_start = ichunk1 * chunk_size;
            let token_end = (token_start + chunk_size).min(work.n_tokens);

            for r in row_start..row_end {
                for t in token_start..token_end {
                    let row_blocks: &[crate::types::BlockQ5_K] =
                        std::slice::from_raw_parts(
                            (work.weight_ptr as *const u8)
                                .add(r * work.row_stride)
                                as *const crate::types::BlockQ5_K,
                            work.nb,
                        );
                    let input_blocks =
                        &quant_input[t * work.nb..(t + 1) * work.nb];
                    let result =
                        vec_dot::vec_dot_q5_k_q8_k(row_blocks, input_blocks);
                    *(work.output_ptr as *mut f32)
                        .add(t * work.out_features + r) = result;
                }
            }
        }
    }

    let row_stride = if weight_stride > 0 {
        weight_stride
    } else {
        nb * std::mem::size_of::<crate::types::BlockQ5_K>()
    };

    // Use thread-local counter for GEMM chunks
    let mut work = TwoPhaseWork {
        input_ptr: input.as_ptr() as usize,
        quant_buf_ptr: quant_buf_q8_k.as_mut_ptr() as usize,
        weight_ptr: weight_data.as_ptr() as usize,
        output_ptr: output.as_mut_ptr() as usize,
        out_features,
        in_features,
        nb,
        row_stride,
        n_tokens,
        n_threads,
        phase: std::sync::atomic::AtomicI32::new(0),
        completed_quant: std::sync::atomic::AtomicI32::new(0),
    };

    unsafe {
        crate::backend::thread_pool::parallel_fixed_raw(
            n_threads, // Each thread runs work_fn once
            n_threads,
            two_phase_work_fn,
            &mut work as *mut _ as usize,
        );
    }

    Ok(())
}

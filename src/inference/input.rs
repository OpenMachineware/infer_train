// Input quantization types for inference

// Allow quantization format names like Q8_K, Q8_Kx4
#![allow(non_camel_case_types)]

use crate::backend::arm::quant;
use crate::types::*;

/// Quantized input storage with pre-allocated buffer
pub struct QuantizedInput {
    /// Q8_0 format blocks (for Q4_0, Q5_0, Q8_0 weights)
    pub q8_0: Vec<BlockQ8_0>,
    /// Q8_K format blocks (for Q4_K, Q5_K, Q6_K, Q8_K, IQ4_XS weights)
    pub q8_k: Vec<BlockQ8_K>,
    /// Current active format
    pub active: QuantFormat,
}

/// Batch quantized input for prefill: [n_tokens * n_blocks]
pub struct QuantizedInputBatch {
    pub q8_0: Vec<BlockQ8_0>,
    /// Interleaved Q8_0 format for efficient GEMM (4 tokens interleaved)
    /// Used for Q4_0 and IQ4_NL weights
    pub q8_0_interleaved: Vec<BlockQ8_0x4>,
    pub q8_k: Vec<BlockQ8_K>,
    /// Interleaved Q8_K format for efficient GEMM (4 tokens interleaved)
    pub q8_k_interleaved: Vec<BlockQ8_Kx4>,
    pub active: QuantFormat,
    pub n_tokens: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum QuantFormat {
    None,
    Q8_0,
    Q8_0x4, // Interleaved format for Q4_0/IQ4_NL batch GEMM
    Q8_K,
    Q8_Kx4, // Interleaved format for K-quants batch GEMM
}

impl QuantizedInput {
    pub fn new() -> Self {
        Self { q8_0: Vec::new(), q8_k: Vec::new(), active: QuantFormat::None }
    }

    pub fn resize(&mut self, in_features: usize, format: QuantFormat) {
        match format {
            QuantFormat::Q8_0 | QuantFormat::Q8_0x4 => {
                let nb = (in_features + QK8_0 - 1) / QK8_0;
                if self.q8_0.len() != nb {
                    self.q8_0.resize(nb, BlockQ8_0 { d: 0, qs: [0; QK8_0] });
                }
            }
            QuantFormat::Q8_K | QuantFormat::Q8_Kx4 => {
                let nb = (in_features + QK_K - 1) / QK_K;
                if self.q8_k.len() != nb {
                    self.q8_k.resize(nb, unsafe { std::mem::zeroed() });
                }
            }
            QuantFormat::None => {}
        }
        self.active = format;
    }
}

impl QuantizedInputBatch {
    pub fn new() -> Self {
        Self {
            q8_0: Vec::new(),
            q8_0_interleaved: Vec::new(),
            q8_k: Vec::new(),
            q8_k_interleaved: Vec::new(),
            active: QuantFormat::None,
            n_tokens: 0,
        }
    }

    /// Resize for batch processing: n_tokens * in_features
    pub fn resize(
        &mut self,
        n_tokens: usize,
        in_features: usize,
        format: QuantFormat,
    ) {
        self.n_tokens = n_tokens;
        match format {
            QuantFormat::Q8_0 => {
                let nb = n_tokens * ((in_features + QK8_0 - 1) / QK8_0);
                if self.q8_0.len() != nb {
                    self.q8_0.resize(nb, BlockQ8_0 { d: 0, qs: [0; QK8_0] });
                }
            }
            QuantFormat::Q8_0x4 => {
                // Interleaved format: n_tokens/4 groups of blocks
                assert!(
                    n_tokens % 4 == 0,
                    "n_tokens must be multiple of 4 for Q8_0x4"
                );
                let nb = (n_tokens / 4) * ((in_features + QK8_0 - 1) / QK8_0);
                if self.q8_0_interleaved.len() != nb {
                    self.q8_0_interleaved
                        .resize(nb, BlockQ8_0x4 { d: [0; 4], qs: [0; 128] });
                }
            }
            QuantFormat::Q8_K => {
                let nb = n_tokens * ((in_features + QK_K - 1) / QK_K);
                if self.q8_k.len() != nb {
                    self.q8_k.resize(nb, unsafe { std::mem::zeroed() });
                }
            }
            QuantFormat::Q8_Kx4 => {
                // Interleaved format: n_tokens/4 groups of blocks
                assert!(
                    n_tokens % 4 == 0,
                    "n_tokens must be multiple of 4 for Q8_Kx4"
                );
                let nb = (n_tokens / 4) * ((in_features + QK_K - 1) / QK_K);
                if self.q8_k_interleaved.len() != nb {
                    self.q8_k_interleaved
                        .resize(nb, unsafe { std::mem::zeroed() });
                }
            }
            QuantFormat::None => {}
        }
        self.active = format;
    }

    /// Interleave Q8_K data to Q8_Kx4 format for efficient batch GEMM
    /// Must be called after quantize_input_batch with Q8_K format
    /// Uses parallel execution for better performance
    pub fn interleave_q8_k(&mut self, in_features: usize) {
        assert!(self.active == QuantFormat::Q8_K, "Must have Q8_K data first");
        assert!(self.n_tokens % 4 == 0, "n_tokens must be multiple of 4");

        let nb_per_token = (in_features + QK_K - 1) / QK_K;
        let n_interleaved = self.n_tokens / 4;

        self.q8_k_interleaved.resize(n_interleaved * nb_per_token, unsafe {
            std::mem::zeroed()
        });

        // Parallel interleave: each task processes one group of 4 tokens
        #[repr(C)]
        struct InterleaveWork {
            q8_k_ptr: usize,
            q8_k_interleaved_ptr: usize,
            nb_per_token: usize,
            n_interleaved: usize,
        }

        unsafe fn interleave_work_fn(
            group: usize,
            _tid: usize,
            data: *const u8,
        ) {
            let work = &*(data as *const InterleaveWork);
            let token_start = group * 4;

            let q8_k = work.q8_k_ptr as *const BlockQ8_K;
            let q8_k_interleaved =
                work.q8_k_interleaved_ptr as *mut BlockQ8_Kx4;

            for k_block in 0..work.nb_per_token {
                let out_idx = group * work.nb_per_token + k_block;
                let out_block = &mut *q8_k_interleaved.add(out_idx);

                // Copy scales
                for i in 0..4 {
                    let in_idx =
                        (token_start + i) * work.nb_per_token + k_block;
                    out_block.d[i] = (*q8_k.add(in_idx)).d;
                }

                // Interleave qs data
                for j in 0..1024 {
                    let src_offset = (j / 16) * 4 + (j % 4);
                    let src_id = (j % 16) / 4;
                    let in_idx =
                        (token_start + src_id) * work.nb_per_token + k_block;
                    out_block.qs[j] = (*q8_k.add(in_idx)).qs[src_offset];
                }

                // Interleave bsums
                for tok in 0..4 {
                    let in_idx =
                        (token_start + tok) * work.nb_per_token + k_block;
                    for g in 0..16 {
                        out_block.bsums[tok * 16 + g] =
                            (*q8_k.add(in_idx)).bsums[g];
                    }
                }
            }
        }

        let work = InterleaveWork {
            q8_k_ptr: self.q8_k.as_ptr() as usize,
            q8_k_interleaved_ptr: self.q8_k_interleaved.as_mut_ptr() as usize,
            nb_per_token,
            n_interleaved,
        };

        unsafe {
            crate::backend::thread_pool::parallel_stealing_raw(
                n_interleaved,
                crate::backend::thread_pool::optimal_threads(),
                interleave_work_fn,
                &work as *const _ as *const u8,
            );
        }

        self.active = QuantFormat::Q8_Kx4;
    }
}

/// Quantize input into the provided buffer
pub fn quantize_input_to(
    input: &[f32],
    quant_type: QuantType,
    quant_buf: &mut QuantizedInput,
) -> Result<QuantFormat, String> {
    match quant_type {
        QuantType::Q4_0 | QuantType::Q5_0 | QuantType::Q8_0 => {
            quant_buf.resize(input.len(), QuantFormat::Q8_0);
            quant::quantize_q8_0(input, &mut quant_buf.q8_0);
            Ok(QuantFormat::Q8_0)
        }
        QuantType::Q4_K
        | QuantType::Q5_K
        | QuantType::Q6_K
        | QuantType::Q8_K
        | QuantType::IQ4_XS => {
            quant_buf.resize(input.len(), QuantFormat::Q8_K);
            quant::quantize_q8_k(input, &mut quant_buf.q8_k);
            Ok(QuantFormat::Q8_K)
        }
        _ => Err(format!("Unsupported quant type: {:?}", quant_type)),
    }
}

/// Batch quantize input: [n_tokens * hidden_size] -> QuantizedInputBatch
/// Uses parallel quantization for better prefill performance
pub fn quantize_input_batch(
    input: &[f32],
    hidden_size: usize,
    n_tokens: usize,
    quant_type: QuantType,
    quant_buf: &mut QuantizedInputBatch,
) -> Result<QuantFormat, String> {
    match quant_type {
        QuantType::Q4_0 | QuantType::Q5_0 | QuantType::Q8_0 => {
            quant_buf.resize(n_tokens, hidden_size, QuantFormat::Q8_0);
            let nb_per_token = (hidden_size + QK8_0 - 1) / QK8_0;

            // Parallel quantization using thread pool
            #[repr(C)]
            struct QuantWork {
                input_ptr: usize,
                buf_ptr: usize,
                hidden_size: usize,
                nb_per_token: usize,
            }

            unsafe fn quant_work_fn(
                token_idx: usize,
                _tid: usize,
                data: *const u8,
            ) {
                let work = &*(data as *const QuantWork);
                let in_start = token_idx * work.hidden_size;
                let out_start = token_idx * work.nb_per_token;
                let input_slice = std::slice::from_raw_parts(
                    (work.input_ptr as *const f32).add(in_start),
                    work.hidden_size,
                );
                let buf_slice = std::slice::from_raw_parts_mut(
                    (work.buf_ptr as *mut BlockQ8_0).add(out_start),
                    work.nb_per_token,
                );
                quant::quantize_q8_0(input_slice, buf_slice);
            }

            let work = QuantWork {
                input_ptr: input.as_ptr() as usize,
                buf_ptr: quant_buf.q8_0.as_mut_ptr() as usize,
                hidden_size,
                nb_per_token,
            };

            unsafe {
                crate::backend::thread_pool::parallel_stealing_raw(
                    n_tokens,
                    crate::backend::thread_pool::optimal_threads(),
                    quant_work_fn,
                    &work as *const _ as *const u8,
                );
            }
            Ok(QuantFormat::Q8_0)
        }
        QuantType::Q4_K
        | QuantType::Q5_K
        | QuantType::Q6_K
        | QuantType::Q8_K
        | QuantType::IQ4_XS => {
            quant_buf.resize(n_tokens, hidden_size, QuantFormat::Q8_K);
            let nb_per_token = (hidden_size + QK_K - 1) / QK_K;

            // Parallel quantization using thread pool
            #[repr(C)]
            struct QuantWork {
                input_ptr: usize,
                buf_ptr: usize,
                hidden_size: usize,
                nb_per_token: usize,
            }

            unsafe fn quant_work_fn(
                token_idx: usize,
                _tid: usize,
                data: *const u8,
            ) {
                let work = &*(data as *const QuantWork);
                let in_start = token_idx * work.hidden_size;
                let out_start = token_idx * work.nb_per_token;
                let input_slice = std::slice::from_raw_parts(
                    (work.input_ptr as *const f32).add(in_start),
                    work.hidden_size,
                );
                let buf_slice = std::slice::from_raw_parts_mut(
                    (work.buf_ptr as *mut BlockQ8_K).add(out_start),
                    work.nb_per_token,
                );
                quant::quantize_q8_k(input_slice, buf_slice);
            }

            let work = QuantWork {
                input_ptr: input.as_ptr() as usize,
                buf_ptr: quant_buf.q8_k.as_mut_ptr() as usize,
                hidden_size,
                nb_per_token,
            };

            unsafe {
                crate::backend::thread_pool::parallel_stealing_raw(
                    n_tokens,
                    crate::backend::thread_pool::optimal_threads(),
                    quant_work_fn,
                    &work as *const _ as *const u8,
                );
            }
            Ok(QuantFormat::Q8_K)
        }
        _ => Err(format!("Unsupported quant type for batch: {:?}", quant_type)),
    }
}

/// Fused quantization: quantize F32 input to Q8_K, then interleave in-place
/// Uses pre-allocated buffer in quant_buf - no heap allocation for interleaved output
///
/// Requirements: n_tokens must be a multiple of 4
pub fn quantize_input_batch_to_q8_k_x4(
    input: &[f32],
    hidden_size: usize,
    n_tokens: usize,
    quant_buf: &mut QuantizedInputBatch,
) -> Result<QuantFormat, String> {
    assert!(
        n_tokens % 4 == 0,
        "n_tokens must be multiple of 4 for Q8_Kx4 format"
    );

    // Step 1: Quantize to Q8_K format (reuses existing optimized code)
    quant_buf.resize(n_tokens, hidden_size, QuantFormat::Q8_K);
    let nb_per_token = (hidden_size + QK_K - 1) / QK_K;

    #[repr(C)]
    struct QuantWork {
        input_ptr: usize,
        buf_ptr: usize,
        hidden_size: usize,
        nb_per_token: usize,
    }

    unsafe fn quant_work_fn(token_idx: usize, _tid: usize, data: *const u8) {
        let work = &*(data as *const QuantWork);
        let in_start = token_idx * work.hidden_size;
        let out_start = token_idx * work.nb_per_token;
        let input_slice = std::slice::from_raw_parts(
            (work.input_ptr as *const f32).add(in_start),
            work.hidden_size,
        );
        let buf_slice = std::slice::from_raw_parts_mut(
            (work.buf_ptr as *mut BlockQ8_K).add(out_start),
            work.nb_per_token,
        );
        crate::backend::arm::quant::quantize_q8_k(input_slice, buf_slice);
    }

    let work = QuantWork {
        input_ptr: input.as_ptr() as usize,
        buf_ptr: quant_buf.q8_k.as_mut_ptr() as usize,
        hidden_size,
        nb_per_token,
    };

    unsafe {
        crate::backend::thread_pool::parallel_stealing_raw(
            n_tokens,
            crate::backend::thread_pool::optimal_threads(),
            quant_work_fn,
            &work as *const _ as *const u8,
        );
    }

    // Step 2: Interleave in-place to Q8_Kx4 format
    // This is just a memory transformation, no allocation needed
    quant_buf.interleave_q8_k(hidden_size);

    Ok(QuantFormat::Q8_Kx4)
}

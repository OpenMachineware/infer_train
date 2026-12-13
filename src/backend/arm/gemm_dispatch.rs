// GEMM dispatch system - routes to optimal kernel based on format, platform, and size
// Follows llama.cpp's multi-layer fallback pattern:
// 1. Try interleaved (for F32/Q8_0 input with repacked weights)
// 2. Fallback to standard GEMM with vec_dot

// Allow quantization format names like Q8_K, Q8_0
#![allow(non_camel_case_types)]

use crate::types::{QK_K, QK8_0, QuantType};

/// GEMM kernel capabilities and preferences
/// Each kernel reports whether it can handle a given configuration
#[derive(Debug, Clone, Copy)]
pub struct GemmRequest {
    /// Weight quantization type
    pub weight_type: QuantType,
    /// Input quantization type
    pub input_type: InputType,
    /// Number of output rows (M)
    pub out_features: usize,
    /// Number of input features (K)
    pub in_features: usize,
    /// Number of tokens/batch size (N)
    pub n_tokens: usize,
    /// Number of threads
    pub n_threads: usize,
    /// Whether weights have been repacked (pre-interleaved)
    pub weights_repacked: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputType {
    /// F32 input (can use interleaved path like llama.cpp's repack path)
    F32,
    /// Q8_0 quantized input
    Q8_0,
    /// Q8_K quantized input
    Q8_K,
}

/// Kernel selection result
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmKernel {
    /// Interleaved GEMM (cache-efficient for batch >= 4)
    /// Best for: F32 input, Q8_0 input with supported formats
    Interleaved,
    /// Standard GEMM with work-stealing and vec_dot
    /// Best for: Q8_K input, formats where interleaved is slower
    Standard,
}

impl GemmRequest {
    /// Create a new GEMM request
    pub fn new(
        weight_type: QuantType,
        input_type: InputType,
        out_features: usize,
        in_features: usize,
        n_tokens: usize,
        n_threads: usize,
    ) -> Self {
        Self {
            weight_type,
            input_type,
            out_features,
            in_features,
            n_tokens,
            n_threads,
            weights_repacked: false,
        }
    }

    /// Create a request with repacked weights flag
    pub fn with_repacked(mut self, repacked: bool) -> Self {
        self.weights_repacked = repacked;
        self
    }

    /// Select the optimal kernel for this request
    /// Follows llama.cpp's pattern: try each kernel, use first that returns true
    pub fn select_kernel(&self) -> GemmKernel {
        // Layer 1: Try interleaved GEMM
        if self.can_use_interleaved() {
            return GemmKernel::Interleaved;
        }

        // Layer 2: Fallback to standard GEMM
        GemmKernel::Standard
    }

    /// Check if interleaved GEMM can handle this request
    /// Based on llama.cpp's extra_buffer_type::supports_op logic
    fn can_use_interleaved(&self) -> bool {
        // Batch size requirement: need at least 4 tokens for interleaving
        if self.n_tokens % 4 != 0 {
            return false;
        }

        // Dimension requirements
        match self.input_type {
            InputType::F32 => {
                // F32 input: can use interleaved like llama.cpp's repack path
                // Requires out_features % 8 == 0
                if self.out_features % 8 != 0 {
                    return false;
                }
            }
            InputType::Q8_K => {
                // Q8_K input requires out_features % 8 == 0
                if self.out_features % 8 != 0 {
                    return false;
                }
                if self.in_features % QK_K != 0 {
                    return false;
                }
            }
            InputType::Q8_0 => {
                // Q8_0 input has different alignment requirements
                if self.out_features % 4 != 0 {
                    return false;
                }
                if self.in_features % QK8_0 != 0 {
                    return false;
                }
            }
        }

        // Format-specific performance check
        self.is_interleaved_faster_for_format()
    }

    /// Check if interleaved GEMM is faster than standard for this format
    /// Based on actual performance measurements and llama.cpp's behavior
    /// Also considers cache efficiency for large matrices
    fn is_interleaved_faster_for_format(&self) -> bool {
        // Check cache efficiency first - for large matrices, standard GEMM is better
        // due to better cache behavior with microtiling
        if !self.interleaved_fits_in_cache() {
            // For Q8_K input with large matrices, standard GEMM is faster
            // Standard GEMM uses 16x16 microtiles that fit in L1 cache
            if matches!(self.input_type, InputType::Q8_K) {
                return false;
            }
        }

        match self.weight_type {
            // Q4_K/Q5_K: interleaved is faster for F32/Q8_0 input
            // For Q8_K input, interleaved may still be faster but with cache issues
            QuantType::Q4_K | QuantType::Q5_K => {
                match self.input_type {
                    // F32: use interleaved (like llama.cpp's repack path)
                    InputType::F32 => true,
                    // Q8_0: use interleaved (good performance)
                    InputType::Q8_0 => true,
                    // Q8_K: use standard for large matrices (cache efficiency)
                    // Already handled above, but keep true for small matrices
                    InputType::Q8_K => true,
                }
            }

            // Q6_K: Interleaved only with F32 input and repacked weights
            // Q8_K input is NOT supported in the repack path (commented out in reference)
            // Requires weights to be pre-repacked into interleaved format
            QuantType::Q6_K => {
                // Only F32 input with repacked weights can use interleaved
                self.input_type == InputType::F32 && self.weights_repacked
            }

            // Q4_0/Q5_0 with Q8_0 input: interleaved is faster
            QuantType::Q4_0 | QuantType::Q5_0 | QuantType::Q8_0 => {
                matches!(self.input_type, InputType::Q8_0 | InputType::F32)
            }

            // IQ4_NL: interleaved is faster with Q8_0/F32 input
            QuantType::IQ4_NL => {
                matches!(self.input_type, InputType::Q8_0 | InputType::F32)
            }

            // IQ4_XS: interleaved is SLOWER (5x) due to non-linear quantization overhead
            // Standard GEMM with vec_dot is preferred
            QuantType::IQ4_XS => false,

            // Unknown formats: use standard path for safety
            _ => false,
        }
    }

    /// Check if interleaved GEMM working set fits reasonably in L1 cache
    /// L1 cache on M1 Max is 192 KB per performance core
    /// For large matrices, interleaved GEMM causes cache thrashing
    fn interleaved_fits_in_cache(&self) -> bool {
        // For now, always return true and let the interleaved GEMM's
        // internal chunk size adaptation handle large matrices
        // Standard GEMM has been measured to be slower for these cases
        true
    }
}

/// Convenience function to select kernel
pub fn select_gemm_kernel(
    weight_type: QuantType,
    input_type: InputType,
    out_features: usize,
    in_features: usize,
    n_tokens: usize,
    n_threads: usize,
) -> GemmKernel {
    GemmRequest::new(
        weight_type,
        input_type,
        out_features,
        in_features,
        n_tokens,
        n_threads,
    )
    .select_kernel()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_q5_k_f32_uses_interleaved() {
        // Like llama.cpp's repack path
        let kernel = select_gemm_kernel(
            QuantType::Q5_K,
            InputType::F32,
            8960,
            1536,
            512,
            8,
        );
        assert_eq!(kernel, GemmKernel::Interleaved);
    }

    #[test]
    fn test_q5_k_q8_k_uses_interleaved() {
        let kernel = select_gemm_kernel(
            QuantType::Q5_K,
            InputType::Q8_K,
            8960,
            1536,
            512,
            8,
        );
        assert_eq!(kernel, GemmKernel::Interleaved);
    }

    #[test]
    fn test_q6_k_q8_k_uses_standard() {
        let kernel = select_gemm_kernel(
            QuantType::Q6_K,
            InputType::Q8_K,
            8960,
            1536,
            512,
            8,
        );
        assert_eq!(kernel, GemmKernel::Standard);
    }

    #[test]
    fn test_q6_k_f32_without_repack_uses_standard() {
        let req = GemmRequest::new(
            QuantType::Q6_K,
            InputType::F32,
            8960,
            1536,
            512,
            8,
        );
        // Without repacked weights, should use standard
        assert_eq!(req.select_kernel(), GemmKernel::Standard);
    }

    #[test]
    fn test_q6_k_f32_with_repack_uses_interleaved() {
        let req = GemmRequest::new(
            QuantType::Q6_K,
            InputType::F32,
            8960,
            1536,
            512,
            8,
        )
        .with_repacked(true);
        // With repacked weights, can use interleaved
        assert_eq!(req.select_kernel(), GemmKernel::Interleaved);
    }

    #[test]
    fn test_iq4_xs_uses_standard() {
        let kernel = select_gemm_kernel(
            QuantType::IQ4_XS,
            InputType::Q8_K,
            8960,
            1536,
            512,
            8,
        );
        assert_eq!(kernel, GemmKernel::Standard);
    }

    #[test]
    fn test_small_batch_uses_standard() {
        let kernel = select_gemm_kernel(
            QuantType::Q5_K,
            InputType::Q8_K,
            8960,
            1536,
            1, // n_tokens = 1, too small for interleaved
            8,
        );
        assert_eq!(kernel, GemmKernel::Standard);
    }

    #[test]
    fn test_misaligned_dimensions() {
        // out_features not divisible by 8
        let kernel = select_gemm_kernel(
            QuantType::Q5_K,
            InputType::Q8_K,
            100, // not divisible by 8
            1536,
            512,
            8,
        );
        assert_eq!(kernel, GemmKernel::Standard);
    }
}

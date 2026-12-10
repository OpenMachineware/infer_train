// GEMM dispatch system - routes to optimal kernel based on format, platform, and size
// Each kernel decides if it can handle the request; fallback to vec_dot if none can

use crate::types::{QK_K, QK8_0, QuantType};

/// GEMM kernel capabilities and preferences
/// Each kernel reports whether it can handle a given configuration
#[derive(Debug, Clone, Copy)]
pub struct GemmRequest {
    /// Weight quantization type
    pub weight_type: QuantType,
    /// Input quantization type (Q8_0 or Q8_K)
    pub input_type: InputType,
    /// Number of output rows (M)
    pub out_features: usize,
    /// Number of input features (K)
    pub in_features: usize,
    /// Number of tokens/batch size (N)
    pub n_tokens: usize,
    /// Number of threads
    pub n_threads: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputType {
    Q8_0,
    Q8_K,
}

/// Kernel selection result
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmKernel {
    /// Interleaved GEMM (cache-efficient for batch >= 4)
    Interleaved,
    /// Standard GEMM with work-stealing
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
        }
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
    /// Each format has its own conditions based on performance data
    fn can_use_interleaved(&self) -> bool {
        // Batch size requirement: need at least 4 tokens for interleaving
        if self.n_tokens % 4 != 0 {
            return false;
        }

        // Dimension requirements
        match self.input_type {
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
        // Based on benchmark data:
        //   Q5_K: interleaved 920 GFLOPS vs standard 398 GFLOPS (+131%)
        //   IQ4_XS: interleaved 110 GFLOPS vs standard 556 GFLOPS (-80%)
        self.is_interleaved_faster_for_format()
    }

    /// Check if interleaved GEMM is faster than standard for this format
    /// This is the key decision point - based on actual performance measurements
    fn is_interleaved_faster_for_format(&self) -> bool {
        match self.weight_type {
            // K-quants: interleaved is significantly faster
            QuantType::Q4_K | QuantType::Q5_K | QuantType::Q6_K => true,

            // Q4_0/Q5_0 with Q8_0 input: interleaved is faster
            QuantType::Q4_0 | QuantType::Q5_0 | QuantType::Q8_0 => {
                self.input_type == InputType::Q8_0
            }

            // IQ4_NL: interleaved is faster with Q8_0 input
            QuantType::IQ4_NL => self.input_type == InputType::Q8_0,

            // IQ4_XS: interleaved is SLOWER (5x) due to non-linear quantization overhead
            // Standard GEMM with vec_dot is preferred
            QuantType::IQ4_XS => false,

            // Unknown formats: use standard path for safety
            _ => false,
        }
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
    fn test_q5_k_uses_interleaved() {
        let kernel = select_gemm_kernel(
            QuantType::Q5_K,
            InputType::Q8_K,
            8960, // out_features
            1536, // in_features
            512,  // n_tokens
            8,    // n_threads
        );
        assert_eq!(kernel, GemmKernel::Interleaved);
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

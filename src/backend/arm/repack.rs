// Repack module: Convert standard quantization blocks to interleaved format for optimized GEMM
//
// Key optimization:
// Standard format: Each BlockQ5_K contains 256 elements, stored contiguously by row
// Interleaved format: BlockQ5_Kx8 interleaves corresponding data from 8 blocks
//
// Benefit: GEMM reads 8 columns of weights at once, computes 8 columns of output, 8x weight reuse

use crate::types::{
    BlockIQ4NL, BlockIQ4NLx4, BlockIQ4NLx8, BlockIQ4XS, BlockIQ4XSx8,
    BlockQ4_0, BlockQ4_0x4, BlockQ4_K, BlockQ4_Kx8, BlockQ5_K, BlockQ5_Kx8,
    BlockQ6_K, BlockQ6_Kx8, BlockQ8_0, BlockQ8_0x4, BlockQ8_K, BlockQ8_Kx4,
    QK_K, QK4_NL,
};

/// Convert 8 BlockQ5_K to 1 BlockQ5_Kx8
///
/// Follows llama.cpp's make_block_q5_Kx8 implementation
/// interleave_block = 8 or 4 (blocklen)
#[inline]
pub fn repack_q5_k_to_x8(input: &[BlockQ5_K; 8]) -> BlockQ5_Kx8 {
    let mut out = BlockQ5_Kx8 {
        d: [0u16; 8],
        dmin: [0u16; 8],
        scales: [0u8; 96],
        qh: [0u8; 256],
        qs: [0u8; 1024],
    };

    // 1. Copy d and dmin
    for i in 0..8 {
        out.d[i] = input[i].d;
        out.dmin[i] = input[i].dmin;
    }

    // 2. Interleave qs data - following llama.cpp
    // end = QK_K * 4 / interleave_block = 256 * 4 / 4 = 256
    // For each iteration, copy interleave_block bytes
    // Note: For blocklen=4 GEMV, interleave_block=4
    const INTERLEAVE_BLOCK: usize = 4;
    const END: usize = QK_K * 4 / INTERLEAVE_BLOCK; // 256

    for i in 0..END {
        let src_id = i % 8;
        let src_offset = (i / 8) * INTERLEAVE_BLOCK;
        let dst_offset = i * INTERLEAVE_BLOCK;

        out.qs[dst_offset..dst_offset + INTERLEAVE_BLOCK].copy_from_slice(
            &input[src_id].qs[src_offset..src_offset + INTERLEAVE_BLOCK],
        );
    }

    // 3. Interleave qh data - following llama.cpp
    // end / 4 = 32 iterations
    for i in 0..(END / 4) {
        let src_id = i % 8;
        let src_offset = (i / 8) * INTERLEAVE_BLOCK;
        let dst_offset = i * INTERLEAVE_BLOCK;

        out.qh[dst_offset..dst_offset + INTERLEAVE_BLOCK].copy_from_slice(
            &input[src_id].qh[src_offset..src_offset + INTERLEAVE_BLOCK],
        );
    }

    // 4. Repack scales - following llama.cpp exactly
    // BlockQ5_K scales layout: 12 bytes, contains 8 scales and 8 mins (6 bits each)
    for i in 0..4 {
        let mut s = [0u8; 8];
        let mut m = [0u8; 8];

        for j in 0..8 {
            s[j] = input[j].scales[i] & 63;
            m[j] = input[j].scales[i + 4] & 63;
        }

        out.scales[i * 12] = (s[0] & 63) + ((s[4] & 48) << 2);
        out.scales[i * 12 + 1] = (s[1] & 63) + ((s[5] & 48) << 2);
        out.scales[i * 12 + 2] = (s[2] & 63) + ((s[6] & 48) << 2);
        out.scales[i * 12 + 3] = (s[3] & 63) + ((s[7] & 48) << 2);
        out.scales[i * 12 + 4] = (m[0] & 63) + ((m[4] & 48) << 2);
        out.scales[i * 12 + 5] = (m[1] & 63) + ((m[5] & 48) << 2);
        out.scales[i * 12 + 6] = (m[2] & 63) + ((m[6] & 48) << 2);
        out.scales[i * 12 + 7] = (m[3] & 63) + ((m[7] & 48) << 2);
        out.scales[i * 12 + 8] = (s[4] & 15) + ((m[4] & 15) << 4);
        out.scales[i * 12 + 9] = (s[5] & 15) + ((m[5] & 15) << 4);
        out.scales[i * 12 + 10] = (s[6] & 15) + ((m[6] & 15) << 4);
        out.scales[i * 12 + 11] = (s[7] & 15) + ((m[7] & 15) << 4);
    }

    // 5. Second scales loop - process high 4 sub-blocks' scales and mins
    // Combine high 2 bits from scales[i] and low 4 bits from scales[i+8]
    for i in 0..4 {
        let mut s = [0u8; 8];
        let mut m = [0u8; 8];

        for j in 0..8 {
            // scales[i] high 2 bits (bits 6-7) + scales[i+8] low 4 bits (bits 0-3)
            s[j] = ((input[j].scales[i] & 192) >> 2)
                | (input[j].scales[i + 8] & 15);
            // scales[i+4] high 2 bits (bits 6-7) + scales[i+8] high 4 bits (bits 4-7)
            m[j] = ((input[j].scales[i + 4] & 192) >> 2)
                | ((input[j].scales[i + 8] & 240) >> 4);
        }

        out.scales[i * 12 + 48] = (s[0] & 63) + ((s[4] & 48) << 2);
        out.scales[i * 12 + 49] = (s[1] & 63) + ((s[5] & 48) << 2);
        out.scales[i * 12 + 50] = (s[2] & 63) + ((s[6] & 48) << 2);
        out.scales[i * 12 + 51] = (s[3] & 63) + ((s[7] & 48) << 2);
        out.scales[i * 12 + 52] = (m[0] & 63) + ((m[4] & 48) << 2);
        out.scales[i * 12 + 53] = (m[1] & 63) + ((m[5] & 48) << 2);
        out.scales[i * 12 + 54] = (m[2] & 63) + ((m[6] & 48) << 2);
        out.scales[i * 12 + 55] = (m[3] & 63) + ((m[7] & 48) << 2);
        out.scales[i * 12 + 56] = (s[4] & 15) + ((m[4] & 15) << 4);
        out.scales[i * 12 + 57] = (s[5] & 15) + ((m[5] & 15) << 4);
        out.scales[i * 12 + 58] = (s[6] & 15) + ((m[6] & 15) << 4);
        out.scales[i * 12 + 59] = (s[7] & 15) + ((m[7] & 15) << 4);
    }

    out
}

/// Convert weight matrix to interleaved format
///
/// Parameters:
/// - weight: Original weight data, each row contains several BlockQ5_K
/// - out_features: Output feature count (rows)
/// - in_features: Input feature count (columns)
///
/// Returns:
/// - Interleaved weight data
///
/// Note: out_features must be a multiple of 8
pub fn repack_weight_q5_k(
    weight: &[BlockQ5_K],
    out_features: usize,
    in_features: usize,
) -> Vec<BlockQ5_Kx8> {
    let nb = in_features / QK_K;
    assert!(
        out_features % 8 == 0,
        "out_features must be multiple of 8 for interleaved format"
    );
    assert!(nb > 0, "in_features must be multiple of QK_K");

    let n_interleaved = out_features / 8;
    let mut result = Vec::with_capacity(n_interleaved * nb);

    // Process in groups of 8 rows
    for row_group in 0..n_interleaved {
        let row_start = row_group * 8;

        // Process each block in K direction
        for k_block in 0..nb {
            // Collect 8 BlockQ5_K
            let mut input_blocks: [BlockQ5_K; 8] =
                unsafe { std::mem::zeroed() };
            for i in 0..8 {
                let row_idx = row_start + i;
                let block_idx = row_idx * nb + k_block;
                input_blocks[i] = weight[block_idx];
            }

            // Convert to interleaved format
            result.push(repack_q5_k_to_x8(&input_blocks));
        }
    }

    result
}

/// Convert 4 BlockQ8_K to 1 BlockQ8_Kx4
///
/// Follows llama.cpp's ggml_quantize_mat_q8_K_4x4_generic implementation
/// with blck_size_interleave = 4 (not 8!)
///
/// Element-wise interleaving with groups of 4:
/// - qs[0..3] = token 0 elements 0-3
/// - qs[4..7] = token 1 elements 0-3
/// - qs[8..11] = token 2 elements 0-3
/// - qs[12..15] = token 3 elements 0-3
/// - qs[16..19] = token 0 elements 4-7
/// - ...
///
/// This layout is required for NEON vdotq_laneq_s32 which broadcasts
/// 4-byte lanes - each lane must contain one token's elements.
#[inline]
pub fn repack_q8_k_to_x4(input: &[BlockQ8_K; 4]) -> BlockQ8_Kx4 {
    let mut out =
        BlockQ8_Kx4 { d: [0.0f32; 4], qs: [0i8; 1024], bsums: [0i16; 64] };

    // Copy scales
    for i in 0..4 {
        out.d[i] = input[i].d;
    }

    // Interleave qs data - follows llama.cpp's ggml_quantize_mat_q8_K_4x4_generic:
    // For blck_size_interleave = 4:
    // src_offset = (j / 16) * 4 + (j % 4)  - element index
    // src_id = (j % 16) / 4                  - token index
    // Layout: each 16-byte block has token0[0-3], token1[0-3], token2[0-3], token3[0-3]
    for j in 0..(QK_K * 4) {
        let src_offset = (j / 16) * 4 + (j % 4);
        let src_id = (j % 16) / 4;
        out.qs[j] = input[src_id].qs[src_offset];
    }

    // Interleave bsums data - llama.cpp NEON layout:
    // bsums[0..15] = token 0's 16 bsums
    // bsums[16..31] = token 1's 16 bsums
    // bsums[32..47] = token 2's 16 bsums
    // bsums[48..63] = token 3's 16 bsums
    for tok in 0..4 {
        for i in 0..16 {
            out.bsums[tok * 16 + i] = input[tok].bsums[i];
        }
    }

    out
}

/// Convert input matrix to interleaved format
///
/// Parameters:
/// - input: Original input data, each row contains several BlockQ8_K
/// - n_tokens: Token count (rows)
/// - in_features: Input feature count (columns)
///
/// Returns:
/// - Interleaved input data
///
/// Note: n_tokens must be a multiple of 4
pub fn repack_input_q8_k(
    input: &[BlockQ8_K],
    n_tokens: usize,
    in_features: usize,
) -> Vec<BlockQ8_Kx4> {
    let nb = in_features / QK_K;
    assert!(
        n_tokens % 4 == 0,
        "n_tokens must be multiple of 4 for interleaved format"
    );
    assert!(nb > 0, "in_features must be multiple of QK_K");

    let n_interleaved = n_tokens / 4;
    let mut result = Vec::with_capacity(n_interleaved * nb);

    // Process in groups of 4 rows
    for row_group in 0..n_interleaved {
        let row_start = row_group * 4;

        // Process each block in K direction
        for k_block in 0..nb {
            // Collect 4 BlockQ8_K
            let mut input_blocks: [BlockQ8_K; 4] =
                unsafe { std::mem::zeroed() };
            for i in 0..4 {
                let row_idx = row_start + i;
                let block_idx = row_idx * nb + k_block;
                input_blocks[i] = input[block_idx];
            }

            // Convert to interleaved format
            result.push(repack_q8_k_to_x4(&input_blocks));
        }
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_repack_size() {
        // Verify struct sizes
        assert_eq!(std::mem::size_of::<BlockQ5_K>(), 176);
        assert_eq!(std::mem::size_of::<BlockQ5_Kx8>(), 1408); // 8 * 176
    }

    #[test]
    fn test_repack_q5_k_basic() {
        // Create 8 test blocks
        let mut input: [BlockQ5_K; 8] = unsafe { std::mem::zeroed() };

        for i in 0..8 {
            input[i].d = (i + 1) as u16;
            input[i].dmin = (i + 100) as u16;
            // Fill with test data
            for j in 0..128 {
                input[i].qs[j] = ((i * 128 + j) % 256) as u8;
            }
            for j in 0..32 {
                input[i].qh[j] = ((i * 32 + j) % 256) as u8;
            }
        }

        let output = repack_q5_k_to_x8(&input);

        // Verify d and dmin
        for i in 0..8 {
            assert_eq!(output.d[i], (i + 1) as u16);
            assert_eq!(output.dmin[i], (i + 100) as u16);
        }

        // Verify qs interleaved layout
        for i in 0..128 {
            let src_id = i % 8;
            let src_offset = (i / 8) * 8;
            let dst_offset = i * 8;

            for j in 0..8 {
                assert_eq!(
                    output.qs[dst_offset + j],
                    input[src_id].qs[src_offset + j]
                );
            }
        }

        // Verify qh interleaved layout
        for i in 0..32 {
            let src_id = i % 8;
            let src_offset = (i / 8) * 8;
            let dst_offset = i * 8;

            for j in 0..8 {
                assert_eq!(
                    output.qh[dst_offset + j],
                    input[src_id].qh[src_offset + j]
                );
            }
        }
    }
}

// ============================================================================
// Q4_K Interleaved Format
// ============================================================================

/// Convert 8 BlockQ4_K to 1 BlockQ4_Kx8
///
/// Follows llama.cpp's make_block_q4_Kx8 implementation
#[inline]
pub fn repack_q4_k_to_x8(input: &[BlockQ4_K; 8]) -> BlockQ4_Kx8 {
    let mut out = BlockQ4_Kx8 {
        d: [0u16; 8],
        dmin: [0u16; 8],
        scales: [0u8; 96],
        qs: [0u8; 1024],
    };

    // 1. Copy d and dmin
    for i in 0..8 {
        out.d[i] = input[i].d;
        out.dmin[i] = input[i].dmin;
    }

    // 2. Interleave qs data
    const INTERLEAVE_BLOCK: usize = 4;
    const END: usize = QK_K * 4 / INTERLEAVE_BLOCK;

    for i in 0..END {
        let src_id = i % 8;
        let src_offset = (i / 8) * INTERLEAVE_BLOCK;
        let dst_offset = i * INTERLEAVE_BLOCK;

        out.qs[dst_offset..dst_offset + INTERLEAVE_BLOCK].copy_from_slice(
            &input[src_id].qs[src_offset..src_offset + INTERLEAVE_BLOCK],
        );
    }

    // 3. Repack scales - first group (sub-blocks 0-3)
    for i in 0..4 {
        let mut s = [0u8; 8];
        let mut m = [0u8; 8];

        for j in 0..8 {
            s[j] = input[j].scales[i] & 63;
            m[j] = input[j].scales[i + 4] & 63;
        }

        out.scales[i * 12] = (s[0] & 63) + ((s[4] & 48) << 2);
        out.scales[i * 12 + 1] = (s[1] & 63) + ((s[5] & 48) << 2);
        out.scales[i * 12 + 2] = (s[2] & 63) + ((s[6] & 48) << 2);
        out.scales[i * 12 + 3] = (s[3] & 63) + ((s[7] & 48) << 2);
        out.scales[i * 12 + 4] = (m[0] & 63) + ((m[4] & 48) << 2);
        out.scales[i * 12 + 5] = (m[1] & 63) + ((m[5] & 48) << 2);
        out.scales[i * 12 + 6] = (m[2] & 63) + ((m[6] & 48) << 2);
        out.scales[i * 12 + 7] = (m[3] & 63) + ((m[7] & 48) << 2);
        out.scales[i * 12 + 8] = (s[4] & 15) + ((m[4] & 15) << 4);
        out.scales[i * 12 + 9] = (s[5] & 15) + ((m[5] & 15) << 4);
        out.scales[i * 12 + 10] = (s[6] & 15) + ((m[6] & 15) << 4);
        out.scales[i * 12 + 11] = (s[7] & 15) + ((m[7] & 15) << 4);
    }

    // 4. Second scales loop (sub-blocks 4-7)
    for i in 0..4 {
        let mut s = [0u8; 8];
        let mut m = [0u8; 8];

        for j in 0..8 {
            s[j] = ((input[j].scales[i] & 192) >> 2)
                | (input[j].scales[i + 8] & 15);
            m[j] = ((input[j].scales[i + 4] & 192) >> 2)
                | ((input[j].scales[i + 8] & 240) >> 4);
        }

        out.scales[i * 12 + 48] = (s[0] & 63) + ((s[4] & 48) << 2);
        out.scales[i * 12 + 49] = (s[1] & 63) + ((s[5] & 48) << 2);
        out.scales[i * 12 + 50] = (s[2] & 63) + ((s[6] & 48) << 2);
        out.scales[i * 12 + 51] = (s[3] & 63) + ((s[7] & 48) << 2);
        out.scales[i * 12 + 52] = (m[0] & 63) + ((m[4] & 48) << 2);
        out.scales[i * 12 + 53] = (m[1] & 63) + ((m[5] & 48) << 2);
        out.scales[i * 12 + 54] = (m[2] & 63) + ((m[6] & 48) << 2);
        out.scales[i * 12 + 55] = (m[3] & 63) + ((m[7] & 48) << 2);
        out.scales[i * 12 + 56] = (s[4] & 15) + ((m[4] & 15) << 4);
        out.scales[i * 12 + 57] = (s[5] & 15) + ((m[5] & 15) << 4);
        out.scales[i * 12 + 58] = (s[6] & 15) + ((m[6] & 15) << 4);
        out.scales[i * 12 + 59] = (s[7] & 15) + ((m[7] & 15) << 4);
    }

    out
}

/// Convert weight matrix to interleaved format (Q4_K)
pub fn repack_weight_q4_k(
    weight: &[BlockQ4_K],
    out_features: usize,
    in_features: usize,
) -> Vec<BlockQ4_Kx8> {
    let nb = in_features / QK_K;
    assert!(out_features % 8 == 0, "out_features must be multiple of 8");
    assert!(nb > 0, "in_features must be multiple of QK_K");

    let n_interleaved = out_features / 8;
    let mut result = Vec::with_capacity(n_interleaved * nb);

    for row_group in 0..n_interleaved {
        let row_start = row_group * 8;

        for k_block in 0..nb {
            let mut input_blocks: [BlockQ4_K; 8] =
                unsafe { std::mem::zeroed() };
            for i in 0..8 {
                let row_idx = row_start + i;
                input_blocks[i] = weight[row_idx * nb + k_block];
            }
            result.push(repack_q4_k_to_x8(&input_blocks));
        }
    }

    result
}

// ============================================================================
// Q6_K Interleaved Format
// ============================================================================

/// Convert 8 BlockQ6_K to 1 BlockQ6_Kx8
///
/// Follows llama.cpp's make_block_q6_Kx8 implementation
#[inline]
pub fn repack_q6_k_to_x8(input: &[BlockQ6_K; 8]) -> BlockQ6_Kx8 {
    let mut out = BlockQ6_Kx8 {
        d: [0u16; 8],
        scales: [0i8; 128],
        ql: [0u8; 1024],
        qh: [0u8; 512],
    };

    // 1. Copy d
    for i in 0..8 {
        out.d[i] = input[i].d;
    }

    // 2. Interleave ql data
    const INTERLEAVE_BLOCK: usize = 4;
    const END_LS: usize = QK_K * 4 / INTERLEAVE_BLOCK;

    for i in 0..END_LS {
        let src_id = i % 8;
        let src_offset = (i / 8) * INTERLEAVE_BLOCK;
        let dst_offset = i * INTERLEAVE_BLOCK;

        out.ql[dst_offset..dst_offset + INTERLEAVE_BLOCK].copy_from_slice(
            &input[src_id].ql[src_offset..src_offset + INTERLEAVE_BLOCK],
        );
    }

    // 3. Interleave qh data (qh is half the size of ql)
    const END_HS: usize = END_LS / 2;
    for i in 0..END_HS {
        let src_id = i % 8;
        let src_offset = (i / 8) * INTERLEAVE_BLOCK;
        let dst_offset = i * INTERLEAVE_BLOCK;

        out.qh[dst_offset..dst_offset + INTERLEAVE_BLOCK].copy_from_slice(
            &input[src_id].qh[src_offset..src_offset + INTERLEAVE_BLOCK],
        );
    }

    // 4. Interleave scales (16 scales per block, 8 blocks total)
    // scales layout: [scale0_bl0, scale0_bl1, ..., scale0_bl7, scale1_bl0, ..., scale15_bl7]
    for i in 0..8 {
        for j in 0..16 {
            out.scales[j * 8 + i] = input[i].scales[j];
        }
    }

    out
}

/// Convert weight matrix to interleaved format (Q6_K)
pub fn repack_weight_q6_k(
    weight: &[BlockQ6_K],
    out_features: usize,
    in_features: usize,
) -> Vec<BlockQ6_Kx8> {
    let nb = in_features / QK_K;
    assert!(out_features % 8 == 0, "out_features must be multiple of 8");
    assert!(nb > 0, "in_features must be multiple of QK_K");

    let n_interleaved = out_features / 8;
    let mut result = Vec::with_capacity(n_interleaved * nb);

    for row_group in 0..n_interleaved {
        let row_start = row_group * 8;

        for k_block in 0..nb {
            let mut input_blocks: [BlockQ6_K; 8] =
                unsafe { std::mem::zeroed() };
            for i in 0..8 {
                let row_idx = row_start + i;
                input_blocks[i] = weight[row_idx * nb + k_block];
            }
            result.push(repack_q6_k_to_x8(&input_blocks));
        }
    }

    result
}

// ============================================================================
// Q4_0 Interleaved Format (32 elements per block, 4-bit quantization)
// ============================================================================

/// Convert 4 BlockQ4_0 to 1 BlockQ4_0x4
///
/// Q4_0 uses 32 elements per block with 4-bit quantization.
/// BlockQ4_0x4 interleaves 4 blocks for SIMD efficiency.
///
/// Following llama.cpp's make_block_q4_0x4 layout:
/// - src_id = i % 4 (which source block)
/// - src_offset = (i / 4) * blck_size_interleave
/// - dst_offset = i * blck_size_interleave
/// - XOR with 0x88888888 per 4 bytes to convert unsigned to signed
#[inline]
pub fn repack_q4_0_to_x4(input: &[BlockQ4_0; 4]) -> BlockQ4_0x4 {
    let mut out = BlockQ4_0x4 { d: [0u16; 4], qs: [0u8; 64] };

    // Copy scales
    for i in 0..4 {
        out.d[i] = input[i].d;
    }

    // Interleave qs data following llama.cpp layout
    // blck_size_interleave = 4
    // end = QK4_0 * 2 / blck_size_interleave = 32 * 2 / 4 = 16
    const BLCK_SIZE_INTERLEAVE: usize = 4;
    const QK4: usize = 32;
    const END: usize = QK4 * 2 / BLCK_SIZE_INTERLEAVE; // 16

    const XOR_MASK: u32 = 0x88888888;

    for i in 0..END {
        let src_id = i % 4;
        let src_offset = (i / 4) * BLCK_SIZE_INTERLEAVE;
        let dst_offset = i * BLCK_SIZE_INTERLEAVE;

        // Read 4 bytes from source
        let mut elems: u32 = 0;
        unsafe {
            std::ptr::copy_nonoverlapping(
                input[src_id].qs.as_ptr().add(src_offset),
                &mut elems as *mut u32 as *mut u8,
                4,
            );
        }

        // Apply XOR mask to convert unsigned to signed
        elems ^= XOR_MASK;

        // Write to destination
        unsafe {
            std::ptr::copy_nonoverlapping(
                &elems as *const u32 as *const u8,
                out.qs.as_mut_ptr().add(dst_offset),
                4,
            );
        }
    }

    out
}

/// Convert weight matrix to interleaved format (Q4_0)
///
/// Parameters:
/// - weight: Original weight data, each row contains several BlockQ4_0
/// - out_features: Output feature count (rows)
/// - in_features: Input feature count (columns)
///
/// Returns:
/// - Interleaved weight data
///
/// Note: out_features must be a multiple of 4
pub fn repack_weight_q4_0(
    weight: &[BlockQ4_0],
    out_features: usize,
    in_features: usize,
) -> Vec<BlockQ4_0x4> {
    const QK4: usize = 32;
    let nb = in_features / QK4;
    assert!(out_features % 4 == 0, "out_features must be multiple of 4");
    assert!(nb > 0, "in_features must be multiple of 32");

    let n_interleaved = out_features / 4;
    let mut result = Vec::with_capacity(n_interleaved * nb);

    for row_group in 0..n_interleaved {
        let row_start = row_group * 4;

        for k_block in 0..nb {
            let mut input_blocks: [BlockQ4_0; 4] = [
                BlockQ4_0 { d: 0, qs: [0; 16] },
                BlockQ4_0 { d: 0, qs: [0; 16] },
                BlockQ4_0 { d: 0, qs: [0; 16] },
                BlockQ4_0 { d: 0, qs: [0; 16] },
            ];
            for i in 0..4 {
                let row_idx = row_start + i;
                input_blocks[i] = weight[row_idx * nb + k_block];
            }
            result.push(repack_q4_0_to_x4(&input_blocks));
        }
    }

    result
}

// ============================================================================
// Q8_0 Interleaved Format (32 elements per block, 8-bit quantization)
// ============================================================================

/// Convert 4 BlockQ8_0 to 1 BlockQ8_0x4
///
/// Q8_0 uses 32 elements per block with 8-bit quantization.
/// BlockQ8_0x4 interleaves 4 blocks for SIMD efficiency.
///
/// Following llama.cpp's ggml_quantize_mat_q8_0_4x4_generic layout:
/// qs[j] = srcv[src_id][src_offset]
/// where:
///   src_offset = (j / (4 * blck_size_interleave)) * blck_size_interleave + (j % blck_size_interleave)
///   src_id = (j % (4 * blck_size_interleave)) / blck_size_interleave
/// with blck_size_interleave = 4
#[inline]
pub fn repack_q8_0_to_x4(input: &[BlockQ8_0; 4]) -> BlockQ8_0x4 {
    let mut out = BlockQ8_0x4 { d: [0u16; 4], qs: [0i8; 128] };

    // Copy scales
    for i in 0..4 {
        out.d[i] = input[i].d;
    }

    // Interleave qs data following llama.cpp layout
    // blck_size_interleave = 4
    const BLCK_SIZE_INTERLEAVE: usize = 4;
    const QK8: usize = 32;
    const GROUP_SIZE: usize = 4 * BLCK_SIZE_INTERLEAVE; // 16

    for j in 0..(QK8 * 4) {
        let src_offset = (j / GROUP_SIZE) * BLCK_SIZE_INTERLEAVE
            + (j % BLCK_SIZE_INTERLEAVE);
        let src_id = (j % GROUP_SIZE) / BLCK_SIZE_INTERLEAVE;
        out.qs[j] = input[src_id].qs[src_offset];
    }

    out
}

/// Convert input matrix to interleaved format (Q8_0)
///
/// Parameters:
/// - input: Original input data, each row contains several BlockQ8_0
/// - n_tokens: Token count (rows)
/// - in_features: Input feature count (columns)
///
/// Returns:
/// - Interleaved input data
///
/// Note: n_tokens must be a multiple of 4
pub fn repack_input_q8_0(
    input: &[BlockQ8_0],
    n_tokens: usize,
    in_features: usize,
) -> Vec<BlockQ8_0x4> {
    const QK8: usize = 32;
    let nb = in_features / QK8;
    assert!(n_tokens % 4 == 0, "n_tokens must be multiple of 4");
    assert!(nb > 0, "in_features must be multiple of 32");

    let n_interleaved = n_tokens / 4;
    let mut result = Vec::with_capacity(n_interleaved * nb);

    for row_group in 0..n_interleaved {
        let row_start = row_group * 4;

        for k_block in 0..nb {
            let mut input_blocks: [BlockQ8_0; 4] = [
                BlockQ8_0 { d: 0, qs: [0; 32] },
                BlockQ8_0 { d: 0, qs: [0; 32] },
                BlockQ8_0 { d: 0, qs: [0; 32] },
                BlockQ8_0 { d: 0, qs: [0; 32] },
            ];
            for i in 0..4 {
                let row_idx = row_start + i;
                input_blocks[i] = input[row_idx * nb + k_block];
            }
            result.push(repack_q8_0_to_x4(&input_blocks));
        }
    }

    result
}

// ============================================================================
// IQ4_XS Interleaved Format (256 elements per block, 4-bit nonlinear quantization)
// ============================================================================

/// Convert 8 BlockIQ4XS to 1 BlockIQ4XSx8
///
/// IQ4_XS uses 256 elements per block with 4-bit nonlinear quantization.
/// BlockIQ4XSx8 interleaves 8 blocks for SIMD efficiency.
#[inline]
pub fn repack_iq4_xs_to_x8(input: &[BlockIQ4XS; 8]) -> BlockIQ4XSx8 {
    let mut out = BlockIQ4XSx8 {
        d: [0u16; 8],
        scales_h: [0u16; 8],
        scales_l: [0u8; 32],
        qs: [0u8; 1024],
    };

    // Copy d and scales_h
    for i in 0..8 {
        out.d[i] = input[i].d;
        out.scales_h[i] = input[i].scales_h;
    }

    // Interleave scales_l (4 bytes per block, 8 blocks -> 32 bytes)
    // scales_l layout: scales_l[block_idx * 4 + subblock]
    for i in 0..4 {
        for j in 0..8 {
            out.scales_l[j * 4 + i] = input[j].scales_l[i];
        }
    }

    // Interleave qs (128 bytes per block, 8 blocks -> 1024 bytes)
    // Layout expected by GEMM: qs[col * 128 + subblock * 32 + chunk * 4 + i]
    // where col=0..7, subblock=0..3, chunk=0..7, i=0..3
    const QK_XS: usize = 256;
    const BYTES_PER_BLOCK: usize = QK_XS / 2; // 128 bytes

    for col in 0..8 {
        for subblock in 0..4 {
            for chunk in 0..8 {
                for i in 0..4 {
                    // Source: block col, subblock subblock, position chunk*4+i
                    // In BlockIQ4XS, each subblock has 32 bytes, interleaved by chunk of 4
                    let src_offset = subblock * 32 + chunk * 4 + i;
                    // Destination: col * 128 + subblock * 32 + chunk * 4 + i
                    let dst_offset =
                        col * BYTES_PER_BLOCK + subblock * 32 + chunk * 4 + i;
                    out.qs[dst_offset] = input[col].qs[src_offset];
                }
            }
        }
    }

    out
}

/// Convert weight matrix to interleaved format (IQ4_XS)
///
/// Parameters:
/// - weight: Original weight data, each row contains several BlockIQ4XS
/// - out_features: Output feature count (rows)
/// - in_features: Input feature count (columns)
///
/// Returns:
/// - Interleaved weight data
///
/// Note: out_features must be a multiple of 8
pub fn repack_weight_iq4_xs(
    weight: &[BlockIQ4XS],
    out_features: usize,
    in_features: usize,
) -> Vec<BlockIQ4XSx8> {
    let nb = in_features / QK_K;
    assert!(out_features % 8 == 0, "out_features must be multiple of 8");
    assert!(nb > 0, "in_features must be multiple of QK_K");

    let n_interleaved = out_features / 8;
    let mut result = Vec::with_capacity(n_interleaved * nb);

    for row_group in 0..n_interleaved {
        let row_start = row_group * 8;

        for k_block in 0..nb {
            let mut input_blocks: [BlockIQ4XS; 8] =
                unsafe { std::mem::zeroed() };
            for i in 0..8 {
                let row_idx = row_start + i;
                input_blocks[i] = weight[row_idx * nb + k_block];
            }
            result.push(repack_iq4_xs_to_x8(&input_blocks));
        }
    }

    result
}

// ============================================================================
// IQ4_NL Interleaved Format (32 elements per block, 4-bit nonlinear quantization)
// ============================================================================

/// Convert 4 BlockIQ4NL to 1 BlockIQ4NLx4
///
/// IQ4_NL uses 32 elements per block with 4-bit nonlinear quantization.
/// Layout follows llama.cpp's block_iq4_nlx4:
/// qs[k * ncols_interleaved * blocklen + j * blocklen + i]
/// where:
///   ncols_interleaved = 4
///   blocklen = 4
///
/// Unlike Q4_0, no XOR mask is applied - values are used directly with KVALUES lookup.
#[inline]
pub fn repack_iq4_nl_to_x4(input: &[BlockIQ4NL; 4]) -> BlockIQ4NLx4 {
    let mut out = BlockIQ4NLx4 { d: [0u16; 4], qs: [0u8; 64] };

    // Copy scales
    for i in 0..4 {
        out.d[i] = input[i].d;
    }

    // Interleave qs - same layout as Q4_0 but without XOR mask
    // qs layout: k * 16 + j * 4 + i (ncols_interleaved=4, blocklen=4)
    // where k in 0..4 (for 32/8=4 iterations), j in 0..4, i in 0..4
    const BLCK_SIZE_INTERLEAVE: usize = 4;
    const QK4: usize = 32;
    const END: usize = QK4 * 2 / BLCK_SIZE_INTERLEAVE; // 16

    for i in 0..END {
        let src_id = i % 4;
        let src_offset = (i / 4) * BLCK_SIZE_INTERLEAVE;
        let dst_offset = i * BLCK_SIZE_INTERLEAVE;

        // Copy 4 bytes from source (no XOR mask for IQ4_NL)
        out.qs[dst_offset..dst_offset + BLCK_SIZE_INTERLEAVE].copy_from_slice(
            &input[src_id].qs[src_offset..src_offset + BLCK_SIZE_INTERLEAVE],
        );
    }

    out
}

/// Convert weight matrix to interleaved format (IQ4_NL)
///
/// Parameters:
/// - weight: Original weight data, each row contains several BlockIQ4NL
/// - out_features: Output feature count (rows)
/// - in_features: Input feature count (columns)
///
/// Returns:
/// - Interleaved weight data
///
/// Note: out_features must be a multiple of 4
pub fn repack_weight_iq4_nl(
    weight: &[BlockIQ4NL],
    out_features: usize,
    in_features: usize,
) -> Vec<BlockIQ4NLx4> {
    let nb = in_features / QK4_NL;
    assert!(out_features % 4 == 0, "out_features must be multiple of 4");
    assert!(nb > 0, "in_features must be multiple of 32");

    let n_interleaved = out_features / 4;
    let mut result = Vec::with_capacity(n_interleaved * nb);

    for row_group in 0..n_interleaved {
        let row_start = row_group * 4;

        for k_block in 0..nb {
            let mut input_blocks: [BlockIQ4NL; 4] = [
                BlockIQ4NL { d: 0, qs: [0; 16] },
                BlockIQ4NL { d: 0, qs: [0; 16] },
                BlockIQ4NL { d: 0, qs: [0; 16] },
                BlockIQ4NL { d: 0, qs: [0; 16] },
            ];
            for i in 0..4 {
                let row_idx = row_start + i;
                input_blocks[i] = weight[row_idx * nb + k_block];
            }
            result.push(repack_iq4_nl_to_x4(&input_blocks));
        }
    }

    result
}

/// Convert 8 BlockIQ4NL to 1 BlockIQ4NLx8
///
/// IQ4_NL uses 32 elements per block with 4-bit nonlinear quantization.
/// Layout follows llama.cpp's block_iq4_nlx8:
/// qs[k * ncols_interleaved * blocklen + j * blocklen + i]
/// where:
///   ncols_interleaved = 8
///   blocklen = 8
///
/// Unlike Q4_0, no XOR mask is applied - values are used directly with KVALUES lookup.
#[inline]
pub fn repack_iq4_nl_to_x8(input: &[BlockIQ4NL; 8]) -> BlockIQ4NLx8 {
    let mut out = BlockIQ4NLx8 { d: [0u16; 8], qs: [0u8; 128] };

    // Copy scales
    for i in 0..8 {
        out.d[i] = input[i].d;
    }

    // Interleave qs - following llama.cpp layout:
    // qs[k * ncols_interleaved * blocklen + j * blocklen + i]
    // where ncols_interleaved = 8, blocklen = 8, k in 0..2
    // This simplifies to: qs[j * 8 + i] for the first half, then qs[64 + j * 8 + i] for second half
    // But actual layout is more like:
    // For k in 0..2, for j in 0..8, for i in 0..8:
    //   dst[k * 64 + j * 8 + i] = src[j][k * 8 + i]

    const QK4: usize = 32;
    const BLCK_SIZE: usize = 8;

    // Each block has 16 bytes = 128 bits of qs
    // We need to interleave 8 blocks
    // Layout: for each chunk of 8 positions, put 1 byte from each of 8 blocks
    // Then move to next chunk

    for k in 0..(QK4 / BLCK_SIZE) {
        // 0..4 iterations
        for j in 0..8 {
            for i in 0..BLCK_SIZE {
                let src_offset = k * BLCK_SIZE + i;
                let dst_offset = k * 8 * BLCK_SIZE + j * BLCK_SIZE + i;
                out.qs[dst_offset] = input[j].qs[src_offset];
            }
        }
    }

    out
}

/// Convert weight matrix to interleaved format (IQ4_NL) for 8x8 GEMM
///
/// Parameters:
/// - weight: Original weight data, each row contains several BlockIQ4NL
/// - out_features: Output feature count (rows)
/// - in_features: Input feature count (columns)
///
/// Returns:
/// - Interleaved weight data
///
/// Note: out_features must be a multiple of 8
pub fn repack_weight_iq4_nl_x8(
    weight: &[BlockIQ4NL],
    out_features: usize,
    in_features: usize,
) -> Vec<BlockIQ4NLx8> {
    let nb = in_features / QK4_NL;
    assert!(out_features % 8 == 0, "out_features must be multiple of 8");
    assert!(nb > 0, "in_features must be multiple of 32");

    let n_interleaved = out_features / 8;
    let mut result = Vec::with_capacity(n_interleaved * nb);

    for row_group in 0..n_interleaved {
        let row_start = row_group * 8;

        for k_block in 0..nb {
            let mut input_blocks: [BlockIQ4NL; 8] = [
                BlockIQ4NL { d: 0, qs: [0; 16] },
                BlockIQ4NL { d: 0, qs: [0; 16] },
                BlockIQ4NL { d: 0, qs: [0; 16] },
                BlockIQ4NL { d: 0, qs: [0; 16] },
                BlockIQ4NL { d: 0, qs: [0; 16] },
                BlockIQ4NL { d: 0, qs: [0; 16] },
                BlockIQ4NL { d: 0, qs: [0; 16] },
                BlockIQ4NL { d: 0, qs: [0; 16] },
            ];
            for i in 0..8 {
                let row_idx = row_start + i;
                input_blocks[i] = weight[row_idx * nb + k_block];
            }
            result.push(repack_iq4_nl_to_x8(&input_blocks));
        }
    }

    result
}

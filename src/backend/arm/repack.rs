// Repack module: Convert standard quantization blocks to interleaved format for optimized GEMM
//
// Key optimization:
// Standard format: Each BlockQ5_K contains 256 elements, stored contiguously by row
// Interleaved format: BlockQ5_Kx8 interleaves corresponding data from 8 blocks
//
// Benefit: GEMM reads 8 columns of weights at once, computes 8 columns of output, 8x weight reuse

use crate::types::{
    BlockQ4_K, BlockQ4_Kx8, BlockQ5_K, BlockQ5_Kx8, BlockQ6_K, BlockQ6_Kx8,
    BlockQ8_K, BlockQ8_Kx4, QK_K,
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

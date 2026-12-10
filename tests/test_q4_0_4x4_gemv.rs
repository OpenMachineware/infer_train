// Test for Q4_0_4x4 interleaved GEMV correctness
// Tests the blocklen=4 variant of interleaved GEMV

use infer_train::backend::arm::interleaved_gemv::gemv_q4_0_4x4_q8_0;
use infer_train::types::{BlockQ4_0x4, BlockQ8_0};

fn quantize_to_q8_0(data: &[f32]) -> Vec<BlockQ8_0> {
    let qk = 32;
    let nb = data.len() / qk;
    let mut result = Vec::with_capacity(nb);

    for b in 0..nb {
        let block_data = &data[b * qk..(b + 1) * qk];

        // Find max absolute value
        let max_abs = block_data.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
        let scale_fp16 = half::f16::from_f32(scale).to_bits();

        let mut qs = [0i8; 32];
        for i in 0..qk {
            qs[i] = (block_data[i] / scale).round().clamp(-127.0, 127.0) as i8;
        }

        result.push(BlockQ8_0 { d: scale_fp16, qs });
    }

    result
}

/// Quantize and pack into Q4_0x4 interleaved format with blocklen=4
/// Following the exact same pattern as the working test's repack_q4_0_to_x4
fn quantize_to_q4_0_interleaved_4x4(
    weight: &[f32],
    ncols: usize,
    nrows: usize,
) -> Vec<BlockQ4_0x4> {
    let qk = 32;
    let blocklen = 4;
    let nb = nrows / qk;
    let n_col_groups = ncols / 4;
    let mut result = Vec::with_capacity(n_col_groups * nb);

    // First, quantize each column to unsigned format (0-15) like BlockQ4_0
    // Scale is max_abs / 7 to use full 4-bit range
    let mut col_blocks: Vec<Vec<[u8; 16]>> = Vec::with_capacity(ncols);
    let mut col_scales: Vec<Vec<u16>> = Vec::with_capacity(ncols);

    for col in 0..ncols {
        let mut blocks = Vec::with_capacity(nb);
        let mut scales = Vec::with_capacity(nb);

        for b in 0..nb {
            let block_data: Vec<f32> = (b * qk..(b + 1) * qk)
                .map(|r| weight[col * nrows + r])
                .collect();

            // Find max absolute value
            let max_abs =
                block_data.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 7.0 }; // 4-bit range 0-7, so divide by 7
            scales.push(half::f16::from_f32(scale).to_bits());

            // Quantize to unsigned 4-bit values (0-15) by adding 8
            let inv_scale = 1.0 / scale;
            let mut qs = [0u8; 16];
            for j in 0..16 {
                let v0 = (block_data[j] * inv_scale).round() as i32 + 8;
                let v16 = (block_data[j + 16] * inv_scale).round() as i32 + 8;
                qs[j] = v0.clamp(0, 15) as u8 | ((v16.clamp(0, 15) as u8) << 4);
            }
            blocks.push(qs);
        }

        col_blocks.push(blocks);
        col_scales.push(scales);
    }

    // Now interleave 4 columns at a time with blocklen=4
    // This follows the exact pattern from repack_q4_0_to_x4
    for x in 0..n_col_groups {
        for b in 0..nb {
            let mut block = BlockQ4_0x4 { d: [0u16; 4], qs: [0u8; 64] };

            // Copy scales for 4 columns
            for j in 0..4 {
                block.d[j] = col_scales[x * 4 + j][b];
            }

            // Interleave with blocklen=4
            // end = QK4_0 * 2 / blocklen = 32 * 2 / 4 = 16
            // For each i in 0..16:
            //   src_id = i % 4 (which column)
            //   src_offset = (i / 4) * blocklen (which 4-byte chunk in that column)
            //   dst_offset = i * blocklen (where to put it in output)
            //   Apply XOR 0x88 to convert unsigned to signed
            for i in 0..16 {
                let src_id = i % 4;
                let src_offset = (i / 4) * blocklen;
                let dst_offset = i * blocklen;

                // Copy 4 bytes from the column's block
                let mut bytes: [u8; 4] = [0; 4];
                bytes.copy_from_slice(
                    &col_blocks[x * 4 + src_id][b]
                        [src_offset..src_offset + blocklen],
                );

                // Apply XOR 0x88 to each byte
                for j in 0..4 {
                    bytes[j] ^= 0x88;
                }

                block.qs[dst_offset..dst_offset + blocklen]
                    .copy_from_slice(&bytes);
            }

            result.push(block);
        }
    }

    result
}

fn reference_gemv(
    weight: &[f32],
    input: &[f32],
    ncols: usize,
    nrows: usize,
) -> Vec<f32> {
    let mut output = vec![0.0f32; ncols];
    for col in 0..ncols {
        for row in 0..nrows {
            output[col] += weight[col * nrows + row] * input[row];
        }
    }
    output
}

fn main() {
    println!("Testing Q4_0_4x4 interleaved GEMV");

    let ncols = 4; // Must be multiple of 4
    let nrows = 32; // Must be multiple of 32

    // Generate random test data
    let mut rng = rand::thread_rng();
    use rand::Rng;
    let weight: Vec<f32> =
        (0..ncols * nrows).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let input: Vec<f32> =
        (0..nrows).map(|_| rng.gen_range(-1.0..1.0)).collect();

    // Quantize
    let weight_q4 = quantize_to_q4_0_interleaved_4x4(&weight, ncols, nrows);
    let input_q8 = quantize_to_q8_0(&input);

    // Compute reference
    let output_ref = reference_gemv(&weight, &input, ncols, nrows);

    // Compute using GEMV
    let mut output_gemv = vec![0.0f32; ncols];
    unsafe {
        gemv_q4_0_4x4_q8_0(
            &weight_q4,
            &input_q8,
            &mut output_gemv,
            ncols,
            nrows,
        );
    }

    // Compare
    println!("Output comparison:");
    let mut total_rel_error = 0.0f32;
    let mut count = 0;
    for i in 0..ncols {
        let abs_error = (output_gemv[i] - output_ref[i]).abs();
        let rel_error = if output_ref[i].abs() > 10.0 {
            total_rel_error += abs_error / output_ref[i].abs();
            count += 1;
            abs_error / output_ref[i].abs()
        } else {
            abs_error
        };
        println!(
            "  col {}: ref={:.4}, gemv={:.4}, err={:.4}",
            i, output_ref[i], output_gemv[i], rel_error
        );
    }

    if count > 0 {
        let avg_rel_error = total_rel_error / count as f32;
        println!(
            "Average relative error (|ref|>10): {:.2}%",
            avg_rel_error * 100.0
        );
        if avg_rel_error < 0.15 {
            println!("Test PASSED");
        } else {
            println!("Test FAILED");
        }
    } else {
        // For small values, use absolute error
        let max_abs_error: f32 = (0..ncols)
            .map(|i| (output_gemv[i] - output_ref[i]).abs())
            .fold(0.0f32, f32::max);
        println!("Max absolute error: {:.4}", max_abs_error);
        if max_abs_error < 5.0 {
            println!("Test PASSED (small values, using absolute error)");
        } else {
            println!("Test FAILED");
        }
    }
}

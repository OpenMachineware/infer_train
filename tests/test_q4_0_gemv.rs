// Test Q4_0 interleaved GEMV correctness

use infer_train::backend::arm::interleaved_gemv::gemv_q4_0_8x8_q8_0;
use infer_train::backend::arm::repack::{
    repack_q4_0_to_x8, repack_weight_q4_0_x8,
};
use infer_train::types::{BlockQ4_0, BlockQ8_0, fp32_to_fp16};

fn main() {
    // Simple test with all 1s
    println!("Simple test (all 1s):");
    test_simple();

    // Random test
    println!("\nRandom test:");
    test_random();
}

fn test_simple() {
    let n = 32;
    let nc = 8;
    let nr = 1;

    // Quantize weights (all 1s)
    let mut weights_q4_0: Vec<BlockQ4_0> = Vec::new();
    for _ in 0..nc {
        let mut block = BlockQ4_0 { d: 0, qs: [0u8; 16] };
        block.d = fp32_to_fp16(1.0 / 7.0);
        for i in 0..16 {
            block.qs[i] = 0xFF; // All 8s -> 8 * (1/7) = 8/7, but we want 1, so d = 1/7
        }
        weights_q4_0.push(block);
    }

    // Repack to interleaved format
    let weights_interleaved = repack_weight_q4_0_x8(&weights_q4_0, nc, n);

    // Quantize input (all 1s)
    let mut inputs_q8_0: Vec<BlockQ8_0> = Vec::new();
    let mut block = BlockQ8_0 { d: 0, qs: [0i8; 32] };
    block.d = fp32_to_fp16(1.0 / 127.0);
    for i in 0..32 {
        block.qs[i] = 127; // All 127s -> 127 * (1/127) = 1
    }
    inputs_q8_0.push(block);

    // Reference: 32 ones * 1.0 = 32.0
    let output_ref: f32 = 32.0;

    // GEMV
    let mut output_gemv: Vec<f32> = vec![0.0; nc];
    unsafe {
        gemv_q4_0_8x8_q8_0(
            &weights_interleaved,
            &inputs_q8_0,
            &mut output_gemv,
            nc,
            n,
        );
    }

    println!("  Expected: {:.2}", output_ref);
    println!(
        "  Got: {:.2}, {:.2}, {:.2}, {:.2}, {:.2}, {:.2}, {:.2}, {:.2}",
        output_gemv[0],
        output_gemv[1],
        output_gemv[2],
        output_gemv[3],
        output_gemv[4],
        output_gemv[5],
        output_gemv[6],
        output_gemv[7]
    );

    let max_error = output_gemv
        .iter()
        .map(|v| (output_ref - v).abs())
        .fold(0.0_f32, f32::max);
    println!("  Max error: {:.4}", max_error);
}

fn test_random() {
    use rand::Rng;

    let n = 256;
    let nc = 32;
    let nr = 1;
    let nb = n / 32;

    let mut rng = rand::thread_rng();
    let weights_f32: Vec<f32> =
        (0..nc * n).map(|_| rng.gen_range(-2.0..2.0)).collect();
    let inputs_f32: Vec<f32> =
        (0..nr * n).map(|_| rng.gen_range(-1.0..1.0)).collect();

    // Quantize weights to Q4_0
    let mut weights_q4_0: Vec<BlockQ4_0> = Vec::with_capacity(nc * nb);
    for row in 0..nc {
        for b in 0..nb {
            let mut block = BlockQ4_0 { d: 0, qs: [0u8; 16] };
            let start = row * n + b * 32;
            let max_abs = weights_f32[start..start + 32]
                .iter()
                .map(|x| x.abs())
                .fold(0.0_f32, f32::max);
            let scale = if max_abs > 0.0 { max_abs / 7.0 } else { 1.0 };
            block.d = fp32_to_fp16(scale);
            let inv_scale = 1.0 / scale;
            for j in 0..16 {
                // Q4_0 format: byte j has element j in low nibble, element j+16 in high nibble
                let v0 =
                    (weights_f32[start + j] * inv_scale).round() as i32 + 8;
                let v1 = (weights_f32[start + 16 + j] * inv_scale).round()
                    as i32
                    + 8;
                block.qs[j] =
                    v0.clamp(0, 15) as u8 | ((v1.clamp(0, 15) as u8) << 4);
            }
            weights_q4_0.push(block);
        }
    }

    // Repack to interleaved format
    let weights_interleaved = repack_weight_q4_0_x8(&weights_q4_0, nc, n);

    // Quantize inputs to Q8_0
    let mut inputs_q8_0: Vec<BlockQ8_0> = Vec::with_capacity(nr * nb);
    for _tok in 0..nr {
        for b in 0..nb {
            let mut block = BlockQ8_0 { d: 0, qs: [0i8; 32] };
            let start = b * 32;
            let max_abs = inputs_f32[start..start + 32]
                .iter()
                .map(|x| x.abs())
                .fold(0.0_f32, f32::max);
            let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
            block.d = fp32_to_fp16(scale);
            let inv_scale = 1.0 / scale;
            for i in 0..32 {
                block.qs[i] = (inputs_f32[start + i] * inv_scale)
                    .round()
                    .clamp(-127.0, 127.0) as i8;
            }
            inputs_q8_0.push(block);
        }
    }

    // Compute reference output
    let mut output_ref: Vec<f32> = vec![0.0; nc];
    for col in 0..nc {
        for k in 0..n {
            output_ref[col] += weights_f32[col * n + k] * inputs_f32[k];
        }
    }

    // GEMV
    let mut output_gemv: Vec<f32> = vec![0.0; nc];
    unsafe {
        gemv_q4_0_8x8_q8_0(
            &weights_interleaved,
            &inputs_q8_0,
            &mut output_gemv,
            nc,
            n,
        );
    }

    let mut max_error = 0.0_f32;
    let mut total_rel_error = 0.0_f32;
    let mut count = 0;

    for col in 0..nc {
        let error = (output_ref[col] - output_gemv[col]).abs();
        max_error = max_error.max(error);
        // Only count larger outputs to avoid inflated relative error
        if output_ref[col].abs() > 10.0 {
            total_rel_error += error / output_ref[col].abs();
            count += 1;
        }
    }

    println!("  Max absolute error: {:.6}", max_error);
    if count > 0 {
        println!(
            "  Average relative error (|ref|>10): {:.2}%",
            total_rel_error / count as f32 * 100.0
        );
    } else {
        println!("  No outputs with |ref|>10, using RMSE instead");
        let rmse: f32 = (0..nc)
            .map(|col| {
                let e = output_ref[col] - output_gemv[col];
                e * e
            })
            .sum::<f32>()
            .sqrt()
            / nc as f32;
        println!("  RMSE: {:.6}", rmse);
    }

    if count > 0 && (total_rel_error / count as f32) < 0.15 {
        println!("  PASSED!");
    } else if count == 0 {
        println!("  SKIPPED (no valid outputs)");
    } else {
        println!("  FAILED!");
        std::process::exit(1);
    }
}

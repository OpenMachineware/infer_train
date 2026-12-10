// Test Q4_0 interleaved GEMM correctness

use infer_train::backend::arm::interleaved_gemm::gemm_q4_0_4x4_q8_0;
use infer_train::backend::arm::repack::{
    repack_input_q8_0, repack_weight_q4_0,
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
    let nc = 4;
    let nr = 4;

    // Quantize
    let mut weights_q4_0: Vec<BlockQ4_0> = Vec::new();
    for _ in 0..nc {
        let mut block = BlockQ4_0 { d: 0, qs: [0u8; 16] };
        block.d = fp32_to_fp16(1.0 / 7.0);
        for i in 0..16 {
            block.qs[i] = 0xFF;
        }
        weights_q4_0.push(block);
    }

    let weights_interleaved = repack_weight_q4_0(&weights_q4_0, nc, n);

    let mut inputs_q8_0: Vec<BlockQ8_0> = Vec::new();
    for _ in 0..nr {
        let mut block = BlockQ8_0 { d: 0, qs: [0i8; 32] };
        block.d = fp32_to_fp16(1.0 / 127.0);
        for i in 0..32 {
            block.qs[i] = 127;
        }
        inputs_q8_0.push(block);
    }

    let inputs_interleaved = repack_input_q8_0(&inputs_q8_0, nr, n);

    // Reference: 32 ones * 1.0 = 32.0
    let output_ref: f32 = 32.0;

    // GEMM
    let mut output_gemm: Vec<f32> = vec![0.0; nr * nc];
    unsafe {
        gemm_q4_0_4x4_q8_0(
            &weights_interleaved,
            &inputs_interleaved,
            &mut output_gemm,
            nc,
            n,
            nr,
            1,
        );
    }

    println!("  Expected: {:.2}", output_ref);
    println!("  Got: {:.2}", output_gemm[0]);
    println!("  Error: {:.4}", (output_ref - output_gemm[0]).abs());
    println!(
        "  Relative error: {:.2}%",
        (output_ref - output_gemm[0]).abs() / output_ref * 100.0
    );
}

fn test_random() {
    use rand::Rng;

    let n = 256;
    let nc = 16;
    let nr = 8;
    let nb = n / 32;

    let mut rng = rand::thread_rng();
    let weights_f32: Vec<f32> =
        (0..nc * n).map(|_| rng.gen_range(-2.0..2.0)).collect();
    let inputs_f32: Vec<f32> =
        (0..nr * n).map(|_| rng.gen_range(-1.0..1.0)).collect();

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

    let weights_interleaved = repack_weight_q4_0(&weights_q4_0, nc, n);

    let mut inputs_q8_0: Vec<BlockQ8_0> = Vec::with_capacity(nr * nb);
    for tok in 0..nr {
        for b in 0..nb {
            let mut block = BlockQ8_0 { d: 0, qs: [0i8; 32] };
            let start = tok * n + b * 32;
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

    let inputs_interleaved = repack_input_q8_0(&inputs_q8_0, nr, n);

    let mut output_ref: Vec<f32> = vec![0.0; nr * nc];
    for tok in 0..nr {
        for col in 0..nc {
            for k in 0..n {
                output_ref[tok * nc + col] +=
                    weights_f32[col * n + k] * inputs_f32[tok * n + k];
            }
        }
    }

    let mut output_gemm: Vec<f32> = vec![0.0; nr * nc];
    unsafe {
        gemm_q4_0_4x4_q8_0(
            &weights_interleaved,
            &inputs_interleaved,
            &mut output_gemm,
            nc,
            n,
            nr,
            1,
        );
    }

    let mut max_error = 0.0_f32;
    let mut total_rel_error = 0.0_f32;
    let mut count = 0;

    for tok in 0..nr {
        for col in 0..nc {
            let error = (output_ref[tok * nc + col]
                - output_gemm[tok * nc + col])
                .abs();
            max_error = max_error.max(error);
            if output_ref[tok * nc + col].abs() > 1.0 {
                total_rel_error += error / output_ref[tok * nc + col].abs();
                count += 1;
            }
        }
    }

    println!("  Max absolute error: {:.6}", max_error);
    println!(
        "  Average relative error: {:.2}%",
        total_rel_error / count as f32 * 100.0
    );

    if (total_rel_error / count as f32) < 0.15 {
        println!("  PASSED!");
    } else {
        println!("  FAILED!");
        std::process::exit(1);
    }
}

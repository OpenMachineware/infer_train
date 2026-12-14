// Micro-benchmark to compare fused quantization implementations
// Tests: scalar vs NEON vs two-pass (quantize + interleave)

use clap::Parser;
use std::time::Instant;

use infer_train::types::{BlockQ8_K, BlockQ8_Kx4, QK_K};

#[derive(Parser)]
struct Args {
    /// Number of tokens (must be multiple of 4)
    #[arg(short = 't', long, default_value = "512")]
    n_tokens: usize,

    /// Hidden size (must be multiple of 256)
    #[arg(short = 'h', long, default_value = "4096")]
    hidden_size: usize,

    /// Number of iterations
    #[arg(short = 'r', long, default_value = "10")]
    reps: usize,
}

fn main() {
    let args = Args::parse();
    assert!(args.n_tokens % 4 == 0, "n_tokens must be multiple of 4");
    assert!(
        args.hidden_size % QK_K == 0,
        "hidden_size must be multiple of 256"
    );

    let n_groups = args.n_tokens / 4;
    let nb_per_group = args.hidden_size / QK_K;

    // Generate random input
    let mut input = vec![0.0f32; args.n_tokens * args.hidden_size];
    for i in 0..input.len() {
        input[i] = (rand::random::<f32>() - 0.5) * 2.0; // [-1, 1)
    }

    println!("=== Fused Quantization Benchmark ===");
    println!("n_tokens: {}", args.n_tokens);
    println!("hidden_size: {}", args.hidden_size);
    println!("n_groups: {}", n_groups);
    println!("nb_per_group: {}", nb_per_group);
    println!();

    // Test 1: Scalar fused version
    let mut output_scalar =
        vec![unsafe { std::mem::zeroed() }; n_groups * nb_per_group];
    let mut times_scalar = Vec::new();

    for rep in 0..args.reps {
        let start = Instant::now();

        for group in 0..n_groups {
            let input_offset = group * 4 * args.hidden_size;
            let output_offset = group * nb_per_group;

            infer_train::backend::arm::quant::quantize_f32_to_q8_k_x4(
                &input[input_offset..],
                &mut output_scalar[output_offset..],
                args.hidden_size,
            );
        }

        times_scalar.push(start.elapsed().as_micros() as f64 / 1000.0);
    }

    // Test 2: NEON fused version
    let mut output_neon =
        vec![unsafe { std::mem::zeroed() }; n_groups * nb_per_group];
    let mut times_neon = Vec::new();

    for rep in 0..args.reps {
        let start = Instant::now();

        for group in 0..n_groups {
            let input_offset = group * 4 * args.hidden_size;
            let output_offset = group * nb_per_group;

            unsafe {
                infer_train::backend::arm::quant::quantize_f32_to_q8_k_x4_neon(
                    &input[input_offset..],
                    &mut output_neon[output_offset..],
                    args.hidden_size,
                );
            }
        }

        times_neon.push(start.elapsed().as_micros() as f64 / 1000.0);
    }

    // Test 3: Two-pass version (quantize + interleave)
    let mut q8_k_buf =
        vec![unsafe { std::mem::zeroed() }; args.n_tokens * nb_per_group];
    let mut output_twopass =
        vec![unsafe { std::mem::zeroed() }; n_groups * nb_per_group];
    let mut times_twopass = Vec::new();

    for rep in 0..args.reps {
        let start = Instant::now();

        // Step 1: Quantize to Q8_K
        infer_train::backend::arm::quant::quantize_q8_k(&input, &mut q8_k_buf);

        // Step 2: Interleave to Q8_Kx4
        for group in 0..n_groups {
            let token_start = group * 4;
            for k_block in 0..nb_per_group {
                let out_idx = group * nb_per_group + k_block;
                let out_block: &mut BlockQ8_Kx4 = &mut output_twopass[out_idx];

                // Copy scales
                for tok in 0..4 {
                    let in_idx = (token_start + tok) * nb_per_group + k_block;
                    out_block.d[tok] = q8_k_buf[in_idx].d;
                }

                // Interleave qs
                for j in 0..1024 {
                    let src_offset = (j / 16) * 4 + (j % 4);
                    let src_id = (j % 16) / 4;
                    let in_idx =
                        (token_start + src_id) * nb_per_group + k_block;
                    out_block.qs[j] = q8_k_buf[in_idx].qs[src_offset];
                }

                // Interleave bsums
                for tok in 0..4 {
                    let in_idx = (token_start + tok) * nb_per_group + k_block;
                    for g in 0..16 {
                        out_block.bsums[tok * 16 + g] =
                            q8_k_buf[in_idx].bsums[g];
                    }
                }
            }
        }

        times_twopass.push(start.elapsed().as_micros() as f64 / 1000.0);
    }

    // Results
    let avg_scalar: f64 =
        times_scalar.iter().sum::<f64>() / times_scalar.len() as f64;
    let avg_neon: f64 =
        times_neon.iter().sum::<f64>() / times_neon.len() as f64;
    let avg_twopass: f64 =
        times_twopass.iter().sum::<f64>() / times_twopass.len() as f64;

    println!("=== Results ===");
    println!("Scalar fused:  {:8.2} ms (baseline)", avg_scalar);
    println!(
        "NEON fused:    {:8.2} ms ({:+.1}%)",
        avg_neon,
        100.0 * (avg_neon - avg_scalar) / avg_scalar
    );
    println!(
        "Two-pass:      {:8.2} ms ({:+.1}%)",
        avg_twopass,
        100.0 * (avg_twopass - avg_scalar) / avg_scalar
    );
    println!();

    // Verify correctness
    let mut errors = 0;
    for i in 0..output_scalar.len().min(output_neon.len()) {
        for j in 0..4 {
            if (output_scalar[i].d[j] - output_neon[i].d[j]).abs() > 0.001 {
                errors += 1;
            }
        }
        for j in 0..1024 {
            if output_scalar[i].qs[j] != output_neon[i].qs[j] {
                errors += 1;
            }
        }
    }

    if errors > 0 {
        println!(
            "WARNING: {} differences between scalar and NEON output",
            errors
        );
    } else {
        println!("✓ Scalar and NEON outputs match");
    }
}

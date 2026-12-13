// Compare fused vs separate F16->F32 conversion in flash attention
// Test 1: F16 KV with separate conversion (convert F16->F32, then call F32 flash attention)
// Test 2: F16 KV with fused conversion (call F16 flash attention directly)

use clap::Parser;
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::flash_attn::{flash_attn_f16, flash_attn_f32};

#[derive(Parser)]
struct Args {
    /// Head dimension
    #[arg(long, default_value = "128")]
    head_dim: usize,

    /// Number of KV positions
    #[arg(long, default_value = "1024")]
    n_kv: usize,

    /// Number of iterations for warmup
    #[arg(long, default_value = "10")]
    warmup: usize,

    /// Number of iterations for benchmark
    #[arg(long, default_value = "100")]
    iterations: usize,
}

#[cfg(target_arch = "aarch64")]
fn main() {
    let args = Args::parse();

    println!("=== F16 Flash Attention: Fused vs Separate Conversion ===");
    println!("head_dim: {}", args.head_dim);
    println!("n_kv: {}", args.n_kv);
    println!();

    // Prepare test data
    let q: Vec<f32> =
        (0..args.head_dim).map(|i| (i as f32 * 0.01).sin()).collect();
    let k_f16: Vec<half::f16> = (0..args.n_kv * args.head_dim)
        .map(|i| half::f16::from_f32((i as f32 * 0.001).cos()))
        .collect();
    let v_f16: Vec<half::f16> = (0..args.n_kv * args.head_dim)
        .map(|i| half::f16::from_f32((i as f32 * 0.001).sin()))
        .collect();

    let scale = 1.0 / (args.head_dim as f32).sqrt();

    // Test 1: Separate conversion (F16->F32 first, then F32 flash attention)
    let mut output_separate = vec![0.0f32; args.head_dim];

    // Warmup
    for _ in 0..args.warmup {
        let k_f32: Vec<f32> = k_f16.iter().map(|&f| f.to_f32()).collect();
        let v_f32: Vec<f32> = v_f16.iter().map(|&f| f.to_f32()).collect();
        flash_attn_f32(
            &q,
            &k_f32,
            &v_f32,
            None,
            &mut output_separate,
            args.head_dim,
            args.n_kv,
            scale,
        );
    }

    // Benchmark (include conversion time)
    let start_separate = Instant::now();
    for _ in 0..args.iterations {
        let k_f32: Vec<f32> = k_f16.iter().map(|&f| f.to_f32()).collect();
        let v_f32: Vec<f32> = v_f16.iter().map(|&f| f.to_f32()).collect();
        flash_attn_f32(
            &q,
            &k_f32,
            &v_f32,
            None,
            &mut output_separate,
            args.head_dim,
            args.n_kv,
            scale,
        );
    }
    let elapsed_separate = start_separate.elapsed();

    // Test 2: Fused conversion (F16 flash attention)
    let mut output_fused = vec![0.0f32; args.head_dim];

    // Warmup
    for _ in 0..args.warmup {
        flash_attn_f16(
            &q,
            &k_f16,
            &v_f16,
            None,
            &mut output_fused,
            args.head_dim,
            args.n_kv,
            scale,
        );
    }

    // Benchmark
    let start_fused = Instant::now();
    for _ in 0..args.iterations {
        flash_attn_f16(
            &q,
            &k_f16,
            &v_f16,
            None,
            &mut output_fused,
            args.head_dim,
            args.n_kv,
            scale,
        );
    }
    let elapsed_fused = start_fused.elapsed();

    // Verify correctness
    let max_diff = output_separate
        .iter()
        .zip(output_fused.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    println!("=== Results ===");
    println!();
    println!("Separate conversion (F16->F32 then flash_attn_f32):");
    println!("  Total time: {:.2} ms", elapsed_separate.as_secs_f64() * 1000.0);
    println!(
        "  Time per iteration: {:.3} ms",
        elapsed_separate.as_secs_f64() * 1000.0 / args.iterations as f64
    );

    println!();
    println!("Fused conversion (flash_attn_f16):");
    println!("  Total time: {:.2} ms", elapsed_fused.as_secs_f64() * 1000.0);
    println!(
        "  Time per iteration: {:.3} ms",
        elapsed_fused.as_secs_f64() * 1000.0 / args.iterations as f64
    );

    println!();
    println!("=== Comparison ===");
    let speedup = elapsed_separate.as_secs_f64() / elapsed_fused.as_secs_f64();
    println!("  Speedup (fused vs separate): {:.2}x", speedup);
    println!(
        "  Time saved: {:.2} ms ({:.1}%)",
        (elapsed_separate - elapsed_fused).as_secs_f64() * 1000.0,
        (1.0 - elapsed_fused.as_secs_f64() / elapsed_separate.as_secs_f64())
            * 100.0
    );
    println!("  Output max diff: {:.6}", max_diff);
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

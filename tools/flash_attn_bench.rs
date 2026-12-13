// Flash Attention performance benchmark
// Compare F32 vs F16 KV cache performance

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

    println!("=== Flash Attention Benchmark ===");
    println!("head_dim: {}", args.head_dim);
    println!("n_kv: {}", args.n_kv);
    println!("warmup: {} iterations", args.warmup);
    println!("benchmark: {} iterations", args.iterations);
    println!();

    // Prepare test data
    let q: Vec<f32> =
        (0..args.head_dim).map(|i| (i as f32 * 0.01).sin()).collect();
    let k_f32: Vec<f32> = (0..args.n_kv * args.head_dim)
        .map(|i| (i as f32 * 0.001).cos())
        .collect();
    let v_f32: Vec<f32> = (0..args.n_kv * args.head_dim)
        .map(|i| (i as f32 * 0.001).sin())
        .collect();

    // Convert to F16
    let k_f16: Vec<half::f16> =
        k_f32.iter().map(|&f| half::f16::from_f32(f)).collect();
    let v_f16: Vec<half::f16> =
        v_f32.iter().map(|&f| half::f16::from_f32(f)).collect();

    let scale = 1.0 / (args.head_dim as f32).sqrt();

    // Warmup and benchmark F32
    let mut output_f32 = vec![0.0f32; args.head_dim];

    // Warmup
    for _ in 0..args.warmup {
        flash_attn_f32(
            &q,
            &k_f32,
            &v_f32,
            None,
            &mut output_f32,
            args.head_dim,
            args.n_kv,
            scale,
        );
    }

    // Benchmark F32
    let start_f32 = Instant::now();
    for _ in 0..args.iterations {
        flash_attn_f32(
            &q,
            &k_f32,
            &v_f32,
            None,
            &mut output_f32,
            args.head_dim,
            args.n_kv,
            scale,
        );
    }
    let elapsed_f32 = start_f32.elapsed();

    // Warmup and benchmark F16
    let mut output_f16 = vec![0.0f32; args.head_dim];

    // Warmup
    for _ in 0..args.warmup {
        flash_attn_f16(
            &q,
            &k_f16,
            &v_f16,
            None,
            &mut output_f16,
            args.head_dim,
            args.n_kv,
            scale,
        );
    }

    // Benchmark F16
    let start_f16 = Instant::now();
    for _ in 0..args.iterations {
        flash_attn_f16(
            &q,
            &k_f16,
            &v_f16,
            None,
            &mut output_f16,
            args.head_dim,
            args.n_kv,
            scale,
        );
    }
    let elapsed_f16 = start_f16.elapsed();

    // Verify correctness
    let max_diff = output_f32
        .iter()
        .zip(output_f16.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    println!("=== Results ===");
    println!();
    println!("F32 KV cache:");
    println!("  Total time: {:.2} ms", elapsed_f32.as_secs_f64() * 1000.0);
    println!(
        "  Time per iteration: {:.3} ms",
        elapsed_f32.as_secs_f64() * 1000.0 / args.iterations as f64
    );

    println!();
    println!("F16 KV cache (fused vec_dot):");
    println!("  Total time: {:.2} ms", elapsed_f16.as_secs_f64() * 1000.0);
    println!(
        "  Time per iteration: {:.3} ms",
        elapsed_f16.as_secs_f64() * 1000.0 / args.iterations as f64
    );

    println!();
    println!("=== Comparison ===");
    let speedup = elapsed_f32.as_secs_f64() / elapsed_f16.as_secs_f64();
    println!("  Speedup (F16 vs F32): {:.2}x", speedup);
    println!(
        "  Time saved: {:.2} ms ({:.1}%)",
        (elapsed_f32 - elapsed_f16).as_secs_f64() * 1000.0,
        (1.0 - elapsed_f16.as_secs_f64() / elapsed_f32.as_secs_f64()) * 100.0
    );
    println!("  Output max diff: {:.6}", max_diff);

    // Memory comparison
    let f32_memory = args.n_kv * args.head_dim * 4 * 2; // K + V, 4 bytes each
    let f16_memory = args.n_kv * args.head_dim * 2 * 2; // K + V, 2 bytes each
    println!();
    println!("=== Memory Usage ===");
    println!("  F32 KV cache: {} KB", f32_memory / 1024);
    println!("  F16 KV cache: {} KB", f16_memory / 1024);
    println!(
        "  Memory saved: {} KB ({:.1}%)",
        (f32_memory - f16_memory) / 1024,
        (1.0 - f16_memory as f64 / f32_memory as f64) * 100.0
    );
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

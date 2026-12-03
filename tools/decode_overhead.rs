// Analyze non-GEMV overhead in decode
// Test: measure quantization, norm, swiglu overhead

use clap::Parser;
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::{
    activation::silu_f32_inplace, quant, rms_norm,
};
#[cfg(target_arch = "aarch64")]
use infer_train::types::QK_K;

#[derive(Parser)]
struct Args {
    #[arg(short, long, default_value = "1000")]
    reps: usize,
}

#[cfg(target_arch = "aarch64")]
fn main() {
    let args = Args::parse();

    // 1.5B model dimensions
    let hidden = 1536;
    let intermediate = 8960;

    println!("=== Non-GEMV Decode Overhead Analysis ===");
    println!("Reps: {}", args.reps);
    println!();

    // Test buffers
    let mut hidden_buf = vec![0.5f32; hidden];
    let mut norm_buf = vec![0.0f32; hidden];
    let mut norm_weights = vec![1.0f32; hidden];

    let mut gate_buf = vec![0.5f32; intermediate];
    let mut up_buf = vec![0.3f32; intermediate];
    let mut gate_times_up = vec![0.0f32; intermediate];

    let nb_intermediate = (intermediate + QK_K - 1) / QK_K;
    let mut quant_buf = vec![unsafe { std::mem::zeroed() }; nb_intermediate];

    // 1. RMS Norm benchmark
    let start = Instant::now();
    for _ in 0..args.reps {
        rms_norm::rms_norm_f32(&hidden_buf, &norm_weights, &mut norm_buf, 1e-5);
    }
    let norm_time = start.elapsed().as_secs_f64() / args.reps as f64 * 1e6;

    // 2. Quantization benchmark (Q8_K)
    let start = Instant::now();
    for _ in 0..args.reps {
        quant::quantize_q8_k(&norm_buf, &mut quant_buf);
    }
    let quant_time = start.elapsed().as_secs_f64() / args.reps as f64 * 1e6;

    // 3. SiLU benchmark
    let start = Instant::now();
    for _ in 0..args.reps {
        silu_f32_inplace(&mut gate_buf);
    }
    let silu_time = start.elapsed().as_secs_f64() / args.reps as f64 * 1e6;

    // 4. Element-wise multiply benchmark
    let start = Instant::now();
    for _ in 0..args.reps {
        for i in 0..intermediate {
            gate_times_up[i] = gate_buf[i] * up_buf[i];
        }
    }
    let mul_time = start.elapsed().as_secs_f64() / args.reps as f64 * 1e6;

    // 5. Quantization benchmark (intermediate size)
    let start = Instant::now();
    for _ in 0..args.reps {
        quant::quantize_q8_k(&gate_times_up, &mut quant_buf);
    }
    let quant_intermediate_time =
        start.elapsed().as_secs_f64() / args.reps as f64 * 1e6;

    println!("| Operation | Size | Time (us) | ns/elem |");
    println!("|-----------|------|-----------|---------|");
    println!(
        "| RMS Norm | {} | {:.2} | {:.2} |",
        hidden,
        norm_time,
        norm_time * 1000.0 / hidden as f64
    );
    println!(
        "| Quantize Q8_K | {} | {:.2} | {:.2} |",
        hidden,
        quant_time,
        quant_time * 1000.0 / hidden as f64
    );
    println!(
        "| SiLU | {} | {:.2} | {:.2} |",
        intermediate,
        silu_time,
        silu_time * 1000.0 / intermediate as f64
    );
    println!(
        "| Element Mul | {} | {:.2} | {:.2} |",
        intermediate,
        mul_time,
        mul_time * 1000.0 / intermediate as f64
    );
    println!(
        "| Quantize Q8_K | {} | {:.2} | {:.2} |",
        intermediate,
        quant_intermediate_time,
        quant_intermediate_time * 1000.0 / intermediate as f64
    );

    // Total per-layer overhead
    let total_per_layer = norm_time * 2.0
        + quant_time
        + silu_time
        + mul_time
        + quant_intermediate_time;
    println!();
    println!(
        "Estimated per-layer non-GEMV overhead: {:.2} us",
        total_per_layer
    );
    println!(
        "For 28 layers: {:.2} us = {:.2} ms",
        total_per_layer * 28.0,
        total_per_layer * 28.0 / 1000.0
    );

    // Prevent optimization
    if norm_buf[0] + quant_buf[0].d > 1e30 {
        println!("{:?} {:?}", norm_buf, quant_buf);
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

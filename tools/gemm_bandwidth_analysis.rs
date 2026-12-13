// GEMM bandwidth and cache analysis
use clap::Parser;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "8960")]
    out_features: usize,
    #[arg(long, default_value = "1536")]
    in_features: usize,
    #[arg(long, default_value = "512")]
    n_tokens: usize,
    #[arg(long, default_value = "3")]
    iterations: usize,
}

fn main() {
    let args = Args::parse();

    println!("=== GEMM Bandwidth Analysis ===");
    println!(
        "Shape: {}x{} x {}x{}",
        args.out_features, args.in_features, args.in_features, args.n_tokens
    );
    println!();

    // Calculate theoretical memory bandwidth requirements
    let weight_bytes = args.out_features * args.in_features * 2 / 8; // Q5_K ~2 bits per weight
    let input_bytes = args.n_tokens * args.in_features * 8 / 8; // Q8_K = 1 byte per value
    let output_bytes = args.n_tokens * args.out_features * 4; // F32 output

    let total_read = weight_bytes + input_bytes;
    let total_write = output_bytes;
    let total_traffic = total_read + total_write;

    println!("Memory traffic per GEMM:");
    println!("  Weights: {} MB", weight_bytes as f64 / 1e6);
    println!("  Input: {} MB", input_bytes as f64 / 1e6);
    println!("  Output: {} MB", output_bytes as f64 / 1e6);
    println!("  Total: {} MB", total_traffic as f64 / 1e6);
    println!();

    // M1 Max memory bandwidth: ~400 GB/s
    let m1max_bandwidth_gbs = 400.0;

    // Calculate theoretical minimum time (bandwidth bound)
    let min_time_s = total_traffic as f64 / (m1max_bandwidth_gbs * 1e9);
    println!("M1 Max theoretical bandwidth: {} GB/s", m1max_bandwidth_gbs);
    println!("Minimum time (bandwidth bound): {:.2} ms", min_time_s * 1000.0);
    println!();

    // FLOPS calculation
    let flops = 2.0
        * args.out_features as f64
        * args.in_features as f64
        * args.n_tokens as f64;
    println!("FLOPS per GEMM: {:.2e}", flops);

    // Test Q5_K interleaved GEMM
    let nb = args.in_features / 256;
    let n_row_groups = args.out_features / 8;
    let n_token_groups = args.n_tokens / 4;

    let weight_size = n_row_groups * nb;
    let mut weight_data =
        vec![
            unsafe { std::mem::zeroed::<infer_train::types::BlockQ5_Kx8>() };
            weight_size
        ];

    let input_size = n_token_groups * nb;
    let mut input_data =
        vec![
            unsafe { std::mem::zeroed::<infer_train::types::BlockQ8_Kx4>() };
            input_size
        ];

    let output_size = args.n_tokens * args.out_features;
    let mut output_data = vec![0.0f32; output_size];

    // Warm up
    for _ in 0..2 {
        unsafe {
            infer_train::backend::arm::interleaved_gemm::gemm_q5_k_x8_q8_k_x4(
                &weight_data,
                &input_data,
                &mut output_data,
                args.out_features,
                args.in_features,
                args.n_tokens,
                8,
            );
        }
    }

    // Measure performance
    let start = std::time::Instant::now();
    for _ in 0..args.iterations {
        unsafe {
            infer_train::backend::arm::interleaved_gemm::gemm_q5_k_x8_q8_k_x4(
                &weight_data,
                &input_data,
                &mut output_data,
                args.out_features,
                args.in_features,
                args.n_tokens,
                8,
            );
        }
    }
    let elapsed = start.elapsed();
    let per_iter_ms = elapsed.as_millis() as f64 / args.iterations as f64;

    // Calculate achieved bandwidth
    let achieved_bandwidth_gbs =
        total_traffic as f64 / (per_iter_ms / 1000.0) / 1e9;
    let bandwidth_efficiency =
        achieved_bandwidth_gbs / m1max_bandwidth_gbs * 100.0;

    // Calculate GFLOPS
    let gflops = flops / (per_iter_ms * 1e6);

    println!("\n=== Results ===");
    println!("Time per GEMM: {:.2} ms", per_iter_ms);
    println!("Achieved bandwidth: {:.1} GB/s", achieved_bandwidth_gbs);
    println!("Bandwidth efficiency: {:.1}%", bandwidth_efficiency);
    println!("Performance: {:.0} GFLOPS", gflops);

    // Analysis
    println!("\n=== Analysis ===");
    if bandwidth_efficiency < 30.0 {
        println!(
            "Low bandwidth efficiency - possible cache misses or compute bound"
        );
    } else if bandwidth_efficiency > 60.0 {
        println!("Good bandwidth efficiency - near memory bound");
    } else {
        println!("Moderate bandwidth efficiency - mixed compute/memory bound");
    }

    // Calculate arithmetic intensity
    let ai = flops / total_traffic as f64; // FLOPS/byte
    println!("Arithmetic intensity: {:.2} FLOPS/byte", ai);

    // Roofline analysis
    let peak_gflops = 2500.0; // Approximate M1 Max CPU peak
    let compute_bound_time = flops / (peak_gflops * 1e9) * 1000.0; // ms
    let memory_bound_time =
        total_traffic as f64 / (m1max_bandwidth_gbs * 1e9) * 1000.0; // ms

    println!("\n=== Roofline ===");
    println!(
        "Compute bound time: {:.2} ms (at {} GFLOPS)",
        compute_bound_time, peak_gflops
    );
    println!(
        "Memory bound time: {:.2} ms (at {} GB/s)",
        memory_bound_time, m1max_bandwidth_gbs
    );
    println!("Actual time: {:.2} ms", per_iter_ms);

    if compute_bound_time > memory_bound_time {
        println!("Bottleneck: Compute bound");
    } else {
        println!("Bottleneck: Memory bound");
    }

    let efficiency_vs_roofline = memory_bound_time / per_iter_ms * 100.0;
    println!("Efficiency vs memory bound: {:.1}%", efficiency_vs_roofline);
}

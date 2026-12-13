// Test GEMM thread scaling
use clap::Parser;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "8960")]
    out_features: usize,
    #[arg(long, default_value = "1536")]
    in_features: usize,
    #[arg(long, default_value = "512")]
    n_tokens: usize,
    #[arg(long, default_value = "5")]
    iterations: usize,
}

fn main() {
    let args = Args::parse();

    let out_features = args.out_features;
    let in_features = args.in_features;
    let n_tokens = args.n_tokens;

    println!("GEMM Thread Scaling Test");
    println!(
        "Shape: {}x{} x {}x{}",
        out_features, in_features, in_features, n_tokens
    );
    println!();

    let nb = in_features / 256;
    let n_row_groups = out_features / 8;
    let n_token_groups = n_tokens / 4;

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

    let output_size = n_tokens * out_features;
    let mut output_data = vec![0.0f32; output_size];

    let flops =
        2.0 * out_features as f64 * in_features as f64 * n_tokens as f64;

    for &n_threads in &[1, 2, 4, 8] {
        // Warm up
        for _ in 0..2 {
            unsafe {
                infer_train::backend::arm::interleaved_gemm::gemm_q5_k_x8_q8_k_x4(
                    &weight_data,
                    &input_data,
                    &mut output_data,
                    out_features,
                    in_features,
                    n_tokens,
                    n_threads,
                );
            }
        }

        let start = std::time::Instant::now();
        for _ in 0..args.iterations {
            unsafe {
                infer_train::backend::arm::interleaved_gemm::gemm_q5_k_x8_q8_k_x4(
                    &weight_data,
                    &input_data,
                    &mut output_data,
                    out_features,
                    in_features,
                    n_tokens,
                    n_threads,
                );
            }
        }
        let elapsed = start.elapsed();
        let per_iter = elapsed.as_millis() as f64 / args.iterations as f64;
        let gflops = flops / (per_iter * 1e6);

        println!(
            "{:2} threads: {:6.1} ms, {:6.0} GFLOPS, speedup: {:.2}x",
            n_threads,
            per_iter,
            gflops,
            if n_threads == 1 { 1.0 } else { 1.0 } // Will compute later
        );
    }
}

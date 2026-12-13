// Test different chunk sizes for GEMM
use clap::Parser;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "8960")]
    out_features: usize,
    #[arg(long, default_value = "1536")]
    in_features: usize,
    #[arg(long, default_value = "512")]
    n_tokens: usize,
}

fn main() {
    let args = Args::parse();

    println!("=== Chunk Size Impact Test ===");
    println!(
        "Shape: {}x{} x {}x{}",
        args.out_features, args.in_features, args.in_features, args.n_tokens
    );
    println!();

    // L1 cache: 192 KB
    // BlockQ5_Kx8 size: 1408 bytes
    // Blocks that fit in L1: 192*1024/1408 = 139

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

    let flops = 2.0
        * args.out_features as f64
        * args.in_features as f64
        * args.n_tokens as f64;

    // Test different configurations by modifying interleaved GEMM
    // For now, just test the default
    println!("Testing current implementation:");
    for &n_threads in &[1, 8] {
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
                    n_threads,
                );
            }
        }

        let iterations = 3;
        let start = std::time::Instant::now();
        for _ in 0..iterations {
            unsafe {
                infer_train::backend::arm::interleaved_gemm::gemm_q5_k_x8_q8_k_x4(
                    &weight_data,
                    &input_data,
                    &mut output_data,
                    args.out_features,
                    args.in_features,
                    args.n_tokens,
                    n_threads,
                );
            }
        }
        let elapsed = start.elapsed();
        let per_iter = elapsed.as_millis() as f64 / iterations as f64;
        let gflops = flops / (per_iter * 1e6);

        // Calculate memory traffic
        let q5k_block_size = 1408usize;
        let q8k_block_size = 1168usize;
        let weight_bytes = n_row_groups * nb * q5k_block_size;
        let input_bytes = n_token_groups * nb * q8k_block_size;
        let output_bytes = args.n_tokens * args.out_features * 4;
        let total_bytes = weight_bytes + input_bytes + output_bytes;
        let bandwidth_gbs = total_bytes as f64 / (per_iter / 1000.0) / 1e9;

        println!(
            "  {} threads: {:.1} ms, {:.0} GFLOPS, {:.1} GB/s bandwidth",
            n_threads, per_iter, gflops, bandwidth_gbs
        );
    }

    println!();
    println!("=== Chunk Size Analysis ===");
    println!("BlockQ5_Kx8 size: 1408 bytes");
    println!("L1 cache: 192 KB = 139 blocks max");
    println!();

    // Calculate for different chunk sizes
    for &chunk_cols in &[256, 128, 64, 32, 16] {
        let col_groups = chunk_cols / 8;
        let weight_blocks = col_groups * nb;
        let weight_kb = weight_blocks * 1408 / 1024;
        let fits_l1 = weight_kb < 192;

        println!(
            "Chunk cols={}: {} weight blocks = {} KB, fits L1: {}",
            chunk_cols, weight_blocks, weight_kb, fits_l1
        );
    }
}

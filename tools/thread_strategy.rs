// Compare thread allocation strategies for GEMM
use clap::Parser;
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::types::{BlockQ5_K, BlockQ8_K, QK_K};

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "8960")]
    rows: usize, // gate_up output (intermediate * 2)
    #[arg(long, default_value = "1536")]
    cols: usize,
    #[arg(long, default_value = "512")]
    batch: usize,
}

#[cfg(target_arch = "aarch64")]
fn main() {
    let args = Args::parse();
    let rows = args.rows;
    let cols = args.cols;
    let batch = args.batch;
    let n_threads = 8;
    let nb = cols / QK_K;

    println!("=== Thread Strategy Comparison ===");
    println!("Shape: {}x{} x {}x{}", rows, cols, cols, batch);
    println!("nr0 (rows) = {}, nr1 (batch) = {}", rows, batch);
    println!("nr0 > nr1: {} (should parallelize rows)", rows > batch);

    // Create test data
    const Q5K_SIZE: usize = 176;
    let weight_size = rows * nb * Q5K_SIZE;
    let weights: Vec<u8> = vec![0u8; weight_size];
    let input: Vec<BlockQ8_K> = vec![BlockQ8_K::default(); batch * nb];
    let mut output = vec![0.0f32; batch * rows];

    // Test current implementation
    println!("\n--- Current implementation ---");
    let start = Instant::now();
    let _ = infer_train::backend::arm::gemm::mul_mat_q5_k(
        &weights, 0, &input, &mut output, rows, cols, batch, n_threads
    );
    let current_time = start.elapsed();
    println!("Time: {:?}", current_time);

    // Show chunk strategy
    let chunk_size = 16;
    let nchunk0 = (rows + chunk_size - 1) / chunk_size;
    let nchunk1 = (batch + chunk_size - 1) / chunk_size;
    println!("Default chunk_size=16: nchunk0={}, nchunk1={}, total={}",
             nchunk0, nchunk1, nchunk0 * nchunk1);

    // reference strategy
    let nr0 = rows;
    let nr1 = batch;
    let (llama_nchunk0, llama_nchunk1) = if nchunk0 * nchunk1 < n_threads * 4 {
        if nr0 > nr1 { (n_threads, 1) } else { (1, n_threads) }
    } else {
        (nchunk0, nchunk1)
    };
    println!("reference strategy: nchunk0={}, nchunk1={}, total={}",
             llama_nchunk0, llama_nchunk1, llama_nchunk0 * llama_nchunk1);

    let dr0 = (nr0 + llama_nchunk0 - 1) / llama_nchunk0;
    let dr1 = (nr1 + llama_nchunk1 - 1) / llama_nchunk1;
    println!("  -> each thread processes {} rows x {} tokens", dr0, dr1);
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This tool only runs on aarch64");
}

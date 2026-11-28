// Micro-benchmark for vec_dot operations
use clap::Parser;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "1000000")]
    iterations: usize,
}

fn main() {
    let args = Args::parse();

    // Create test data for Q5_K (256 values per block)
    let nb = 16; // 16 blocks = 4096 elements
    let weight_size = nb * std::mem::size_of::<infer_train::types::BlockQ5_K>();
    let mut weight_data = vec![0u8; weight_size];
    for i in 0..weight_data.len() {
        weight_data[i] = ((i * 7 + 13) % 256) as u8;
    }

    // Create Q8_K input
    let input_size = nb * std::mem::size_of::<infer_train::types::BlockQ8_K>();
    let mut input_data = vec![0u8; input_size];
    for i in 0..input_data.len() {
        input_data[i] = ((i * 11 + 17) % 256) as u8;
    }

    let weight_ptr = weight_data.as_ptr();
    let input_ptr = input_data.as_ptr();

    // Warmup
    let mut sum = 0.0f32;
    for _ in 0..1000 {
        sum += unsafe {
            infer_train::backend::arm::vec_dot::vec_dot_q5_k_q8_k_raw(
                weight_ptr, input_ptr, nb,
            )
        };
    }

    // Benchmark
    let start = Instant::now();
    for _ in 0..args.iterations {
        sum += unsafe {
            infer_train::backend::arm::vec_dot::vec_dot_q5_k_q8_k_raw(
                weight_ptr, input_ptr, nb,
            )
        };
    }
    let elapsed_ns = start.elapsed().as_nanos() as f64;
    let avg_ns = elapsed_ns / args.iterations as f64;

    // Each vec_dot processes 256 * nb = 4096 elements
    // 2 * 4096 FLOPs per call
    let flops = 2.0 * 4096.0 * args.iterations as f64;
    let gflops = flops / (elapsed_ns / 1e9) / 1e9;

    println!("vec_dot Q5_K x Q8_K (nb={} blocks, {} elements)", nb, nb * 256);
    println!("Iterations: {}", args.iterations);
    println!("Avg time: {:.2} ns", avg_ns);
    println!("GFLOPS: {:.2}", gflops);
    println!("(checksum: {})", sum);
}

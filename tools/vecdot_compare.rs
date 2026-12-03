// Compare vec_dot performance for Q4_K, Q5_K, Q6_K
use clap::Parser;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "1000000")]
    iterations: usize,
}

fn main() {
    let args = Args::parse();

    let nb = 16; // 16 blocks = 4096 elements

    // Q4_K test
    let q4_weight_size =
        nb * std::mem::size_of::<infer_train::types::BlockQ4_K>();
    let mut q4_weight_data = vec![0u8; q4_weight_size];
    for i in 0..q4_weight_data.len() {
        q4_weight_data[i] = ((i * 7 + 13) % 256) as u8;
    }

    // Q5_K test
    let q5_weight_size =
        nb * std::mem::size_of::<infer_train::types::BlockQ5_K>();
    let mut q5_weight_data = vec![0u8; q5_weight_size];
    for i in 0..q5_weight_data.len() {
        q5_weight_data[i] = ((i * 7 + 13) % 256) as u8;
    }

    // Q6_K test
    let q6_weight_size =
        nb * std::mem::size_of::<infer_train::types::BlockQ6_K>();
    let mut q6_weight_data = vec![0u8; q6_weight_size];
    for i in 0..q6_weight_data.len() {
        q6_weight_data[i] = ((i * 7 + 13) % 256) as u8;
    }

    // Create Q8_K input
    let input_size = nb * std::mem::size_of::<infer_train::types::BlockQ8_K>();
    let mut input_data = vec![0u8; input_size];
    for i in 0..input_data.len() {
        input_data[i] = ((i * 11 + 17) % 256) as u8;
    }

    let input_ptr = input_data.as_ptr();

    // Benchmark Q4_K
    let q4_ptr = q4_weight_data.as_ptr();
    let mut sum = 0.0f32;
    for _ in 0..1000 {
        sum += unsafe {
            infer_train::backend::arm::vec_dot::vec_dot_q4_k_q8_k_raw(
                q4_ptr, input_ptr, nb,
            )
        };
    }
    let start = Instant::now();
    for _ in 0..args.iterations {
        sum += unsafe {
            infer_train::backend::arm::vec_dot::vec_dot_q4_k_q8_k_raw(
                q4_ptr, input_ptr, nb,
            )
        };
    }
    let q4_time = start.elapsed().as_nanos() as f64;

    // Benchmark Q5_K
    let q5_ptr = q5_weight_data.as_ptr();
    let mut sum = 0.0f32;
    for _ in 0..1000 {
        sum += unsafe {
            infer_train::backend::arm::vec_dot::vec_dot_q5_k_q8_k_raw(
                q5_ptr, input_ptr, nb,
            )
        };
    }
    let start = Instant::now();
    for _ in 0..args.iterations {
        sum += unsafe {
            infer_train::backend::arm::vec_dot::vec_dot_q5_k_q8_k_raw(
                q5_ptr, input_ptr, nb,
            )
        };
    }
    let q5_time = start.elapsed().as_nanos() as f64;

    // Benchmark Q6_K
    let q6_ptr = q6_weight_data.as_ptr();
    let mut sum = 0.0f32;
    for _ in 0..1000 {
        sum += unsafe {
            infer_train::backend::arm::vec_dot::vec_dot_q6_k_q8_k_raw(
                q6_ptr, input_ptr, nb,
            )
        };
    }
    let start = Instant::now();
    for _ in 0..args.iterations {
        sum += unsafe {
            infer_train::backend::arm::vec_dot::vec_dot_q6_k_q8_k_raw(
                q6_ptr, input_ptr, nb,
            )
        };
    }
    let q6_time = start.elapsed().as_nanos() as f64;

    let elements = nb * 256;
    let flops_per_iter = 2.0 * elements as f64;

    println!("vec_dot performance ({} blocks = {} elements):", nb, elements);
    println!(
        "  Q4_K: {:.2} ns ({:.1} GFLOPS)",
        q4_time / args.iterations as f64,
        flops_per_iter * args.iterations as f64 / q4_time * 1e9
    );
    println!(
        "  Q5_K: {:.2} ns ({:.1} GFLOPS)",
        q5_time / args.iterations as f64,
        flops_per_iter * args.iterations as f64 / q5_time * 1e9
    );
    println!(
        "  Q6_K: {:.2} ns ({:.1} GFLOPS)",
        q6_time / args.iterations as f64,
        flops_per_iter * args.iterations as f64 / q6_time * 1e9
    );
}

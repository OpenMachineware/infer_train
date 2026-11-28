use clap::Parser;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "q5_k")]
    quant: String,
    #[arg(long, default_value = "16")]
    nb: usize,
}

fn main() {
    let args = Args::parse();
    use infer_train::backend::arm::vec_dot::{
        vec_dot_q4_k_q8_k_raw, vec_dot_q5_k_q8_k_raw, vec_dot_q6_k_q8_k_raw,
    };
    use infer_train::types::{
        BlockQ4_K, BlockQ5_K, BlockQ6_K, BlockQ8_K, QK_K,
    };

    let nb = args.nb;
    let block_size = match args.quant.as_str() {
        "q4_k" => std::mem::size_of::<BlockQ4_K>(),
        "q5_k" => std::mem::size_of::<BlockQ5_K>(),
        "q6_k" => std::mem::size_of::<BlockQ6_K>(),
        _ => panic!("Unknown quant type"),
    };

    // Create weight and input
    let weight_size = nb * block_size;
    let mut weight_data = vec![0u8; weight_size];
    for i in 0..weight_data.len() {
        weight_data[i] = ((i * 7 + 13) % 256) as u8;
    }

    let input_size = nb * std::mem::size_of::<BlockQ8_K>();
    let mut input_data = vec![0u8; input_size];
    for i in 0..input_data.len() {
        input_data[i] = ((i * 11 + 17) % 256) as u8;
    }

    let weight_ptr = weight_data.as_ptr();
    let input_ptr = input_data.as_ptr();

    // Warmup and benchmark
    let mut sum = 0.0f32;
    let iterations = 500000;

    for _ in 0..1000 {
        sum += match args.quant.as_str() {
            "q4_k" => unsafe {
                vec_dot_q4_k_q8_k_raw(weight_ptr, input_ptr, nb)
            },
            "q5_k" => unsafe {
                vec_dot_q5_k_q8_k_raw(weight_ptr, input_ptr, nb)
            },
            "q6_k" => unsafe {
                vec_dot_q6_k_q8_k_raw(weight_ptr, input_ptr, nb)
            },
            _ => 0.0,
        };
    }

    let start = Instant::now();
    for _ in 0..iterations {
        sum += match args.quant.as_str() {
            "q4_k" => unsafe {
                vec_dot_q4_k_q8_k_raw(weight_ptr, input_ptr, nb)
            },
            "q5_k" => unsafe {
                vec_dot_q5_k_q8_k_raw(weight_ptr, input_ptr, nb)
            },
            "q6_k" => unsafe {
                vec_dot_q6_k_q8_k_raw(weight_ptr, input_ptr, nb)
            },
            _ => 0.0,
        };
    }
    let elapsed_ns = start.elapsed().as_nanos() as f64;
    let avg_ns = elapsed_ns / iterations as f64;

    let flops = 2.0 * (nb * QK_K) as f64 * iterations as f64;
    let gflops = flops / (elapsed_ns / 1e9) / 1e9;

    println!(
        "{} (nb={} blocks, {} elements)",
        args.quant.to_uppercase(),
        nb,
        nb * QK_K
    );
    println!("Avg time: {:.2} ns", avg_ns);
    println!("GFLOPS: {:.2}", gflops);
    println!("(checksum: {})", sum);
}

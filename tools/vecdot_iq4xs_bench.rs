// Micro-benchmark for IQ4_XS vs Q5_K vec_dot
use clap::Parser;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "1000000")]
    iterations: usize,
}

fn main() {
    let args = Args::parse();
    let nb = 16;

    // Create test data for IQ4_XS
    let weight_size = nb * std::mem::size_of::<infer_train::types::BlockIQ4XS>();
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
            infer_train::backend::arm::vec_dot::vec_dot_iq4_xs_q8_k_raw(
                weight_ptr, input_ptr, nb,
            )
        };
    }

    // Benchmark IQ4_XS
    let start = Instant::now();
    for _ in 0..args.iterations {
        sum += unsafe {
            infer_train::backend::arm::vec_dot::vec_dot_iq4_xs_q8_k_raw(
                weight_ptr, input_ptr, nb,
            )
        };
    }
    let iq4xs_time = start.elapsed();
    let iq4xs_ns = iq4xs_time.as_nanos() as f64 / args.iterations as f64;

    // Benchmark Q5_K for comparison
    let q5k_weight_size = nb * std::mem::size_of::<infer_train::types::BlockQ5_K>();
    let mut q5k_weight = vec![0u8; q5k_weight_size];
    for i in 0..q5k_weight.len() {
        q5k_weight[i] = ((i * 7 + 13) % 256) as u8;
    }
    let q5k_ptr = q5k_weight.as_ptr();

    let start = Instant::now();
    for _ in 0..args.iterations {
        sum += unsafe {
            infer_train::backend::arm::vec_dot::vec_dot_q5_k_q8_k_raw(
                q5k_ptr, input_ptr, nb,
            )
        };
    }
    let q5k_time = start.elapsed();
    let q5k_ns = q5k_time.as_nanos() as f64 / args.iterations as f64;

    println!("IQ4_XS vec_dot: {:.2} ns/call", iq4xs_ns);
    println!("Q5_K vec_dot:   {:.2} ns/call", q5k_ns);
    println!("Ratio: {:.2}x", iq4xs_ns / q5k_ns);
    println!("(checksum: {})", sum);
}

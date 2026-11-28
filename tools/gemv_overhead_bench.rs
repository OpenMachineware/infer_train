use clap::Parser;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "4096")]
    m: usize, // output features (rows)
    #[arg(long, default_value = "4096")]
    k: usize, // input features
}

fn main() {
    let args = Args::parse();
    use infer_train::backend::arm::vec_dot::vec_dot_q5_k_q8_k_raw;
    use infer_train::types::{BlockQ5_K, BlockQ8_K, QK_K};

    let nb = args.k / QK_K;
    let row_stride = nb * std::mem::size_of::<BlockQ5_K>();

    // Create weight matrix
    let weight_size = args.m * row_stride;
    let mut weight_data = vec![0u8; weight_size];
    for i in 0..weight_data.len() {
        weight_data[i] = ((i * 7 + 13) % 256) as u8;
    }

    // Create single input vector
    let mut input_q8k: Vec<BlockQ8_K> = vec![unsafe { std::mem::zeroed() }; nb];
    for i in 0..nb {
        input_q8k[i].d = 1.0;
    }

    let mut output = vec![0.0f32; args.m];
    let weight_ptr = weight_data.as_ptr();
    let input_ptr = input_q8k.as_ptr() as *const u8;

    // Warmup
    for _ in 0..10 {
        for i in 0..args.m {
            unsafe {
                output[i] = vec_dot_q5_k_q8_k_raw(
                    weight_ptr.add(i * row_stride),
                    input_ptr,
                    nb,
                );
            }
        }
    }

    // Benchmark - naive loop
    let start = Instant::now();
    for _ in 0..100 {
        for i in 0..args.m {
            unsafe {
                output[i] = vec_dot_q5_k_q8_k_raw(
                    weight_ptr.add(i * row_stride),
                    input_ptr,
                    nb,
                );
            }
        }
    }
    let naive_ms = start.elapsed().as_millis() as f64;

    // Benchmark - with prefetch
    let start = Instant::now();
    for _ in 0..100 {
        for i in 0..args.m {
            unsafe {
                // Prefetch 8 rows ahead
                if i + 8 < args.m {
                    std::arch::asm!(
                        "prfm pldl1keep, [{0}]",
                        in(reg) weight_ptr.add((i + 8) * row_stride),
                        options(nomem, preserves_flags)
                    );
                }
                output[i] = vec_dot_q5_k_q8_k_raw(
                    weight_ptr.add(i * row_stride),
                    input_ptr,
                    nb,
                );
            }
        }
    }
    let prefetch_ms = start.elapsed().as_millis() as f64;

    let flops = 2.0 * args.m as f64 * args.k as f64;
    let naive_gflops = flops * 100.0 / (naive_ms / 1000.0) / 1e9;
    let prefetch_gflops = flops * 100.0 / (prefetch_ms / 1000.0) / 1e9;

    println!("M={} K={} nb={}", args.m, args.k, nb);
    println!(
        "Naive:     {:.2} ms, {:.2} GFLOPS",
        naive_ms / 100.0,
        naive_gflops
    );
    println!(
        "Prefetch:  {:.2} ms, {:.2} GFLOPS",
        prefetch_ms / 100.0,
        prefetch_gflops
    );
    println!(
        "Improvement: {:.1}%",
        (naive_ms - prefetch_ms) / naive_ms * 100.0
    );
}

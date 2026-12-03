// Q6_K stride performance test
use clap::Parser;
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::vec_dot::vec_dot_q6_k_q8_k_raw;
#[cfg(target_arch = "aarch64")]
use infer_train::types::{BlockQ6_K, BlockQ8_K, QK_K};

#[derive(Parser)]
struct Args {
    #[arg(short, long, default_value = "100")]
    reps: usize,
    #[arg(short, long, default_value = "8")]
    threads: usize,
}

#[cfg(target_arch = "aarch64")]
fn main() {
    let args = Args::parse();

    // Create Q6_K weights with different strides
    let nb = 35; // 8960 / 256
    let out_rows = 1536;

    // Contiguous weights (stride = 0)
    let mut weights_contig: Vec<BlockQ6_K> = Vec::with_capacity(out_rows * nb);
    for row in 0..out_rows {
        for i in 0..nb {
            let mut ql = [0u8; 128];
            let mut qh = [0u8; 64];
            for j in 0..128 {
                ql[j] = ((row + i + j) % 64) as u8;
            }
            for j in 0..64 {
                qh[j] = ((row + i + j) % 16) as u8;
            }
            let mut scales = [0i8; 16];
            for j in 0..16 {
                scales[j] = ((row + i + j) % 16) as i8;
            }
            weights_contig.push(BlockQ6_K {
                ql,
                qh,
                scales,
                d: half::f16::to_bits(half::f16::from_f32(0.5)),
            });
        }
    }

    // Input
    let mut input: Vec<BlockQ8_K> = Vec::with_capacity(nb);
    for i in 0..nb {
        let mut qs = [0i8; 256];
        for j in 0..256 {
            qs[j] = ((i + j) % 127) as i8;
        }
        input.push(BlockQ8_K { d: 0.3, qs, bsums: [0i16; 16] });
    }

    let mut output = vec![0.0f32; out_rows];

    // Test contiguous (stride=0)
    let start = Instant::now();
    for _ in 0..args.reps {
        unsafe {
            for row in 0..out_rows {
                let row_ptr =
                    weights_contig.as_ptr().add(row * nb) as *const u8;
                output[row] = vec_dot_q6_k_q8_k_raw(
                    row_ptr,
                    input.as_ptr() as *const u8,
                    nb,
                );
            }
        }
    }
    let time_contig = start.elapsed().as_secs_f64() / args.reps as f64 * 1000.0;

    println!("Q6_K GEMV (1536x8960, contiguous): {:.2} ms", time_contig);
    println!(
        "Q6_K vec_dot avg: {:.2} us/row",
        time_contig * 1000.0 / out_rows as f64
    );

    // Test with model-like stride
    // Simulate stride by using a larger buffer with gaps
    let model_stride = 7350; // bytes per row
    let mut weights_strided: Vec<u8> = vec![0u8; out_rows * model_stride];

    // Copy weights to strided positions
    for row in 0..out_rows {
        unsafe {
            let src = weights_contig.as_ptr().add(row * nb) as *const u8;
            let dst = weights_strided.as_mut_ptr().add(row * model_stride);
            std::ptr::copy_nonoverlapping(
                src,
                dst,
                nb * std::mem::size_of::<BlockQ6_K>(),
            );
        }
    }

    let start = Instant::now();
    for _ in 0..args.reps {
        unsafe {
            for row in 0..out_rows {
                let row_ptr = weights_strided.as_ptr().add(row * model_stride);
                output[row] = vec_dot_q6_k_q8_k_raw(
                    row_ptr,
                    input.as_ptr() as *const u8,
                    nb,
                );
            }
        }
    }
    let time_strided =
        start.elapsed().as_secs_f64() / args.reps as f64 * 1000.0;

    println!("Q6_K GEMV (stride=7350): {:.2} ms", time_strided);
    println!(
        "Q6_K GEMV stride overhead: {:.1}%",
        (time_strided / time_contig - 1.0) * 100.0
    );

    // Prevent optimization
    if output[0] > 1e30 {
        println!("{:?}", output);
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

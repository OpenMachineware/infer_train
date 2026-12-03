// Compare decode GEMV performance directly
// Test: 8 threads, simulate decode workloads

use clap::Parser;
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::gemv::gemv_q5_k_transposed;
#[cfg(target_arch = "aarch64")]
use infer_train::types::{BlockQ5_K, BlockQ8_K, QK_K};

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

    // 1.5B model dimensions
    let hidden = 1536;
    let intermediate = 8960;
    let vocab = 151936;

    println!("=== Decode GEMV Performance Test ===");
    println!("Threads: {}", args.threads);
    println!("Reps: {}", args.reps);
    println!();

    // Test 1: gate_proj (intermediate x hidden) - 8960 rows
    let gate_nb = hidden / QK_K;
    let gate_out = intermediate;
    let mut gate_weights: Vec<BlockQ5_K> =
        Vec::with_capacity(gate_out * gate_nb);
    for row in 0..gate_out {
        for i in 0..gate_nb {
            let mut qs = [0u8; 128];
            for j in 0..128 {
                qs[j] = ((row + i + j) % 256) as u8;
            }
            let mut qh = [0u8; 32];
            for j in 0..32 {
                qh[j] = ((row + i + j) % 256) as u8;
            }
            let mut scales = [0u8; 12];
            for j in 0..12 {
                scales[j] = ((row + i + j) % 64) as u8;
            }
            gate_weights.push(BlockQ5_K {
                d: half::f16::to_bits(half::f16::from_f32(0.5)),
                dmin: half::f16::to_bits(half::f16::from_f32(0.01)),
                scales,
                qh,
                qs,
            });
        }
    }

    let mut gate_input: Vec<BlockQ8_K> = Vec::with_capacity(gate_nb);
    for i in 0..gate_nb {
        let mut qs = [0i8; 256];
        for j in 0..256 {
            qs[j] = ((i + j) % 127) as i8;
        }
        gate_input.push(BlockQ8_K { d: 0.3, qs, bsums: [0i16; 16] });
    }

    let mut gate_output = vec![0.0f32; gate_out];

    // Warmup
    for _ in 0..5 {
        unsafe {
            gemv_q5_k_transposed(
                std::slice::from_raw_parts(
                    gate_weights.as_ptr() as *const u8,
                    gate_out * gate_nb * std::mem::size_of::<BlockQ5_K>(),
                ),
                0,
                &gate_input,
                &mut gate_output,
                gate_out,
                hidden,
                args.threads,
            );
        }
    }

    // Benchmark gate_proj
    let start = Instant::now();
    for _ in 0..args.reps {
        unsafe {
            gemv_q5_k_transposed(
                std::slice::from_raw_parts(
                    gate_weights.as_ptr() as *const u8,
                    gate_out * gate_nb * std::mem::size_of::<BlockQ5_K>(),
                ),
                0,
                &gate_input,
                &mut gate_output,
                gate_out,
                hidden,
                args.threads,
            );
        }
    }
    let gate_time = start.elapsed().as_secs_f64() / args.reps as f64 * 1000.0;

    // Test 2: down_proj (hidden x intermediate) - 1536 rows
    let down_nb = intermediate / QK_K;
    let down_out = hidden;
    let mut down_weights: Vec<BlockQ5_K> =
        Vec::with_capacity(down_out * down_nb);
    for row in 0..down_out {
        for i in 0..down_nb {
            let mut qs = [0u8; 128];
            for j in 0..128 {
                qs[j] = ((row + i + j) % 256) as u8;
            }
            let mut qh = [0u8; 32];
            for j in 0..32 {
                qh[j] = ((row + i + j) % 256) as u8;
            }
            let mut scales = [0u8; 12];
            for j in 0..12 {
                scales[j] = ((row + i + j) % 64) as u8;
            }
            down_weights.push(BlockQ5_K {
                d: half::f16::to_bits(half::f16::from_f32(0.5)),
                dmin: half::f16::to_bits(half::f16::from_f32(0.01)),
                scales,
                qh,
                qs,
            });
        }
    }

    let mut down_input: Vec<BlockQ8_K> = Vec::with_capacity(down_nb);
    for i in 0..down_nb {
        let mut qs = [0i8; 256];
        for j in 0..256 {
            qs[j] = ((i + j) % 127) as i8;
        }
        down_input.push(BlockQ8_K { d: 0.3, qs, bsums: [0i16; 16] });
    }

    let mut down_output = vec![0.0f32; down_out];

    // Warmup
    for _ in 0..5 {
        unsafe {
            gemv_q5_k_transposed(
                std::slice::from_raw_parts(
                    down_weights.as_ptr() as *const u8,
                    down_out * down_nb * std::mem::size_of::<BlockQ5_K>(),
                ),
                0,
                &down_input,
                &mut down_output,
                down_out,
                intermediate,
                args.threads,
            );
        }
    }

    // Benchmark down_proj
    let start = Instant::now();
    for _ in 0..args.reps {
        unsafe {
            gemv_q5_k_transposed(
                std::slice::from_raw_parts(
                    down_weights.as_ptr() as *const u8,
                    down_out * down_nb * std::mem::size_of::<BlockQ5_K>(),
                ),
                0,
                &down_input,
                &mut down_output,
                down_out,
                intermediate,
                args.threads,
            );
        }
    }
    let down_time = start.elapsed().as_secs_f64() / args.reps as f64 * 1000.0;

    // Test 3: output_proj (vocab x hidden) - 151936 rows
    let out_nb = hidden / QK_K;
    let out_rows = vocab;
    let mut out_weights: Vec<BlockQ5_K> = Vec::with_capacity(out_rows * out_nb);
    for row in 0..out_rows {
        for i in 0..out_nb {
            let mut qs = [0u8; 128];
            for j in 0..128 {
                qs[j] = ((row + i + j) % 256) as u8;
            }
            let mut qh = [0u8; 32];
            for j in 0..32 {
                qh[j] = ((row + i + j) % 256) as u8;
            }
            let mut scales = [0u8; 12];
            for j in 0..12 {
                scales[j] = ((row + i + j) % 64) as u8;
            }
            out_weights.push(BlockQ5_K {
                d: half::f16::to_bits(half::f16::from_f32(0.5)),
                dmin: half::f16::to_bits(half::f16::from_f32(0.01)),
                scales,
                qh,
                qs,
            });
        }
    }

    let mut out_input: Vec<BlockQ8_K> = Vec::with_capacity(out_nb);
    for i in 0..out_nb {
        let mut qs = [0i8; 256];
        for j in 0..256 {
            qs[j] = ((i + j) % 127) as i8;
        }
        out_input.push(BlockQ8_K { d: 0.3, qs, bsums: [0i16; 16] });
    }

    let mut out_output = vec![0.0f32; out_rows];

    // Warmup
    for _ in 0..5 {
        unsafe {
            gemv_q5_k_transposed(
                std::slice::from_raw_parts(
                    out_weights.as_ptr() as *const u8,
                    out_rows * out_nb * std::mem::size_of::<BlockQ5_K>(),
                ),
                0,
                &out_input,
                &mut out_output,
                out_rows,
                hidden,
                args.threads,
            );
        }
    }

    // Benchmark output_proj
    let start = Instant::now();
    for _ in 0..args.reps {
        unsafe {
            gemv_q5_k_transposed(
                std::slice::from_raw_parts(
                    out_weights.as_ptr() as *const u8,
                    out_rows * out_nb * std::mem::size_of::<BlockQ5_K>(),
                ),
                0,
                &out_input,
                &mut out_output,
                out_rows,
                hidden,
                args.threads,
            );
        }
    }
    let out_time = start.elapsed().as_secs_f64() / args.reps as f64 * 1000.0;

    println!("| Operation | Rows | K | Time (ms) | us/row |");
    println!("|-----------|------|---|-----------|--------|");
    println!(
        "| gate_proj | {} | {} | {:.2} | {:.2} |",
        gate_out,
        hidden,
        gate_time,
        gate_time * 1000.0 / gate_out as f64
    );
    println!(
        "| down_proj | {} | {} | {:.2} | {:.2} |",
        down_out,
        intermediate,
        down_time,
        down_time * 1000.0 / down_out as f64
    );
    println!(
        "| output_proj | {} | {} | {:.2} | {:.2} |",
        out_rows,
        hidden,
        out_time,
        out_time * 1000.0 / out_rows as f64
    );

    // Prevent optimization
    if gate_output[0] + down_output[0] + out_output[0] > 1e30 {
        println!("{:?} {:?} {:?}", gate_output, down_output, out_output);
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

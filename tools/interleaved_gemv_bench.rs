// Interleaved GEMV performance comparison: our implementation vs reference
// Tests Q4_0x8, Q4_Kx8, Q5_Kx8, Q6_Kx8 formats

use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::interleaved_gemv::{
    gemv_q4_0_8x8_q8_0, gemv_q4_k_x8_q8_k, gemv_q5_k_x8_q8_k, gemv_q6_k_x8_q8_k,
};
#[cfg(target_arch = "aarch64")]
use infer_train::types::{
    BlockQ4_0x8, BlockQ4_Kx8, BlockQ5_Kx8, BlockQ6_Kx8, BlockQ8_0, BlockQ8_K,
    QK_K,
};

const QK4_0: usize = 32;

#[cfg(target_arch = "aarch64")]
fn create_q4_0x8_weights(n_col_groups: usize, nb: usize) -> Vec<BlockQ4_0x8> {
    (0..n_col_groups * nb)
        .map(|idx| {
            let x = idx / nb;
            let b = idx % nb;
            let mut block = BlockQ4_0x8 { d: [0u16; 8], qs: [0u8; 128] };
            for col in 0..8 {
                block.d[col] =
                    half::f16::from_f32(1.0f32 + col as f32 * 0.1f32).to_bits();
            }
            for k in 0..2 {
                for j in 0..8 {
                    for i in 0..8 {
                        let idx = k * 64 + j * 8 + i;
                        block.qs[idx] =
                            ((x * 17 + b * 13 + j * 7 + i * 3) % 256) as u8;
                    }
                }
            }
            block
        })
        .collect()
}

#[cfg(target_arch = "aarch64")]
fn create_q8_0_input(nb: usize) -> Vec<BlockQ8_0> {
    (0..nb)
        .map(|i| BlockQ8_0 {
            d: half::f16::from_f32(1.0f32).to_bits(),
            qs: core::array::from_fn(|j| ((i * 17 + j * 3 + 5) % 256) as i8),
        })
        .collect()
}

#[cfg(target_arch = "aarch64")]
fn create_q4_kx8_weights(n_col_groups: usize, nb: usize) -> Vec<BlockQ4_Kx8> {
    (0..n_col_groups * nb)
        .map(|idx| {
            let x = idx / nb;
            let b = idx % nb;
            BlockQ4_Kx8 {
                d: core::array::from_fn(|col| {
                    half::f16::from_f32(1.0f32 + col as f32 * 0.1f32).to_bits()
                }),
                dmin: [0u16; 8],
                scales: core::array::from_fn(|i| {
                    ((x * 7 + b * 11 + i * 3) % 64) as u8
                }),
                qs: core::array::from_fn(|i| {
                    ((x * 17 + b * 13 + i * 5) % 256) as u8
                }),
            }
        })
        .collect()
}

#[cfg(target_arch = "aarch64")]
fn create_q5_kx8_weights(n_col_groups: usize, nb: usize) -> Vec<BlockQ5_Kx8> {
    (0..n_col_groups * nb)
        .map(|idx| {
            let x = idx / nb;
            let b = idx % nb;
            BlockQ5_Kx8 {
                d: core::array::from_fn(|col| {
                    half::f16::from_f32(1.0f32 + col as f32 * 0.1f32).to_bits()
                }),
                dmin: [0u16; 8],
                scales: core::array::from_fn(|i| {
                    ((x * 7 + b * 11 + i * 3) % 64) as u8
                }),
                qh: core::array::from_fn(|i| {
                    ((x * 13 + b * 17 + i) % 256) as u8
                }),
                qs: core::array::from_fn(|i| {
                    ((x * 17 + b * 13 + i * 5) % 256) as u8
                }),
            }
        })
        .collect()
}

#[cfg(target_arch = "aarch64")]
fn create_q6_kx8_weights(n_col_groups: usize, nb: usize) -> Vec<BlockQ6_Kx8> {
    (0..n_col_groups * nb)
        .map(|idx| {
            let x = idx / nb;
            let b = idx % nb;
            BlockQ6_Kx8 {
                d: core::array::from_fn(|col| {
                    half::f16::from_f32(1.0f32 + col as f32 * 0.1f32).to_bits()
                }),
                scales: core::array::from_fn(|i| ((x + i) % 64 - 32) as i8),
                ql: core::array::from_fn(|i| {
                    ((x * 17 + b * 13 + i * 3) % 256) as u8
                }),
                qh: core::array::from_fn(|i| {
                    ((x * 13 + b * 17 + i * 5) % 256) as u8
                }),
            }
        })
        .collect()
}

#[cfg(target_arch = "aarch64")]
fn create_q8_k_input(nb: usize) -> Vec<BlockQ8_K> {
    (0..nb)
        .map(|i| BlockQ8_K {
            d: 1.0f32,
            qs: core::array::from_fn(|j| ((i * 17 + j * 3 + 5) % 256) as i8),
            bsums: core::array::from_fn(|j| ((i + j) % 100) as i16),
        })
        .collect()
}

#[cfg(target_arch = "aarch64")]
fn bench_q4_0x8(
    out_features: usize,
    in_features: usize,
    iterations: usize,
) -> f64 {
    let n_col_groups = out_features / 8;
    let nb = in_features / QK4_0;

    let weights = create_q4_0x8_weights(n_col_groups, nb);
    let input = create_q8_0_input(nb);
    let mut output = vec![0.0f32; out_features];

    // Warmup
    for _ in 0..100 {
        unsafe {
            gemv_q4_0_8x8_q8_0(
                &weights,
                &input,
                &mut output,
                out_features,
                in_features,
            );
        }
    }

    // Benchmark
    let start = Instant::now();
    for _ in 0..iterations {
        unsafe {
            gemv_q4_0_8x8_q8_0(
                &weights,
                &input,
                &mut output,
                out_features,
                in_features,
            );
        }
    }
    let ns_per_call = start.elapsed().as_nanos() as f64 / iterations as f64;
    2.0 * (out_features * in_features) as f64 / (ns_per_call / 1e9) / 1e9
}

#[cfg(target_arch = "aarch64")]
fn bench_q4_kx8(
    out_features: usize,
    in_features: usize,
    iterations: usize,
) -> f64 {
    let n_col_groups = out_features / 8;
    let nb = in_features / QK_K;

    let weights = create_q4_kx8_weights(n_col_groups, nb);
    let input = create_q8_k_input(nb);
    let mut output = vec![0.0f32; out_features];

    // Warmup
    for _ in 0..100 {
        unsafe {
            gemv_q4_k_x8_q8_k(
                &weights,
                &input,
                &mut output,
                out_features,
                in_features,
            );
        }
    }

    // Benchmark
    let start = Instant::now();
    for _ in 0..iterations {
        unsafe {
            gemv_q4_k_x8_q8_k(
                &weights,
                &input,
                &mut output,
                out_features,
                in_features,
            );
        }
    }
    let ns_per_call = start.elapsed().as_nanos() as f64 / iterations as f64;
    2.0 * (out_features * in_features) as f64 / (ns_per_call / 1e9) / 1e9
}

#[cfg(target_arch = "aarch64")]
fn bench_q5_kx8(
    out_features: usize,
    in_features: usize,
    iterations: usize,
) -> f64 {
    let n_col_groups = out_features / 8;
    let nb = in_features / QK_K;

    let weights = create_q5_kx8_weights(n_col_groups, nb);
    let input = create_q8_k_input(nb);
    let mut output = vec![0.0f32; out_features];

    // Warmup
    for _ in 0..100 {
        unsafe {
            gemv_q5_k_x8_q8_k(
                &weights,
                &input,
                &mut output,
                out_features,
                in_features,
            );
        }
    }

    // Benchmark
    let start = Instant::now();
    for _ in 0..iterations {
        unsafe {
            gemv_q5_k_x8_q8_k(
                &weights,
                &input,
                &mut output,
                out_features,
                in_features,
            );
        }
    }
    let ns_per_call = start.elapsed().as_nanos() as f64 / iterations as f64;
    2.0 * (out_features * in_features) as f64 / (ns_per_call / 1e9) / 1e9
}

#[cfg(target_arch = "aarch64")]
fn bench_q6_kx8(
    out_features: usize,
    in_features: usize,
    iterations: usize,
) -> f64 {
    let n_col_groups = out_features / 8;
    let nb = in_features / QK_K;

    let weights = create_q6_kx8_weights(n_col_groups, nb);
    let input = create_q8_k_input(nb);
    let mut output = vec![0.0f32; out_features];

    // Warmup
    for _ in 0..100 {
        unsafe {
            gemv_q6_k_x8_q8_k(
                &weights,
                &input,
                &mut output,
                out_features,
                in_features,
            );
        }
    }

    // Benchmark
    let start = Instant::now();
    for _ in 0..iterations {
        unsafe {
            gemv_q6_k_x8_q8_k(
                &weights,
                &input,
                &mut output,
                out_features,
                in_features,
            );
        }
    }
    let ns_per_call = start.elapsed().as_nanos() as f64 / iterations as f64;
    2.0 * (out_features * in_features) as f64 / (ns_per_call / 1e9) / 1e9
}

#[cfg(target_arch = "aarch64")]
fn main() {
    let out_features = 4096;
    let in_features = 4096;
    let iterations = 10000;

    println!("=== Interleaved GEMV Performance Benchmark ===");
    println!("Shape: {}x1 x {}x8 (interleaved)", out_features, in_features);
    println!();

    println!("Format          GFLOPS");
    println!("----------------------");

    let gflops_q4_0 = bench_q4_0x8(out_features, in_features, iterations);
    println!("Q4_0 x8         {:.1}", gflops_q4_0);

    let gflops_q4_k = bench_q4_kx8(out_features, in_features, iterations);
    println!("Q4_K x8         {:.1}", gflops_q4_k);

    let gflops_q5_k = bench_q5_kx8(out_features, in_features, iterations);
    println!("Q5_K x8         {:.1}", gflops_q5_k);

    let gflops_q6_k = bench_q6_kx8(out_features, in_features, iterations);
    println!("Q6_K x8         {:.1}", gflops_q6_k);

    println!();
    println!("Run reference benchmark for comparison:");
    println!(
        "  cd llama.cpp-official/bench_vecdot && DYLD_LIBRARY_PATH=../build/bin ./bench_interleaved_gemv"
    );
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

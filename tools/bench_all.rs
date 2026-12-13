// Comprehensive benchmark: ALL GEMV and GEMM variants
// Tests: Q4_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL
// Variants: 4x4, 4x8, 8x8, 8x4

use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::gemm::{
    mul_mat_iq4_nl, mul_mat_iq4_xs, mul_mat_q4_0, mul_mat_q4_k, mul_mat_q5_k,
    mul_mat_q6_k,
};
#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::interleaved_gemv::{
    gemv_iq4_nl_4x4_q8_0, gemv_iq4_nl_x8_q8_0_parallel,
    gemv_iq4_xs_x8_q8_k_parallel, gemv_q4_0_4x4_q8_0, gemv_q4_0_4x8_q8_0,
    gemv_q4_0_8x8_q8_0, gemv_q4_0_8x8_q8_0_parallel, gemv_q4_k_x8_q8_k,
    gemv_q4_k_x8_q8_k_parallel, gemv_q5_k_x8_q8_k, gemv_q5_k_x8_q8_k_parallel,
    gemv_q6_k_x8_q8_k, gemv_q6_k_x8_q8_k_parallel, gemv_q8_0_4x4_q8_0,
    gemv_q8_0_4x8_q8_0,
};
#[cfg(target_arch = "aarch64")]
use infer_train::types::{
    BlockI4, BlockIQ4XSx8, BlockQ4_0, BlockQ4_0x4, BlockQ4_0x8, BlockQ4_Kx8,
    BlockQ5_Kx8, BlockQ6_Kx8, BlockQ8_0, BlockQ8_K, QK_K,
};

const QK4_0: usize = 32;

// Helper functions for creating test data
#[cfg(target_arch = "aarch64")]
fn create_q4_0x4_weights(n_col_groups: usize, nb: usize) -> Vec<BlockQ4_0x4> {
    (0..n_col_groups * nb)
        .map(|idx| {
            let x = idx / nb;
            let b = idx % nb;
            let mut block = BlockQ4_0x4 { d: [0u16; 4], qs: [0u8; 64] };
            for col in 0..4 {
                block.d[col] =
                    half::f16::from_f32(1.0f32 + col as f32 * 0.1f32).to_bits();
            }
            for (i, q) in block.qs.iter_mut().enumerate() {
                *q = ((x * 17 + b * 13 + i * 7) % 256) as u8;
            }
            block
        })
        .collect()
}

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
            for (i, q) in block.qs.iter_mut().enumerate() {
                *q = ((x * 17 + b * 13 + i * 7) % 256) as u8;
            }
            block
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
fn create_iq4xs_x8_weights(
    n_col_groups: usize,
    nb: usize,
) -> Vec<BlockIQ4XSx8> {
    (0..n_col_groups * nb)
        .map(|idx| {
            let x = idx / nb;
            let b = idx % nb;
            BlockIQ4XSx8 {
                d: core::array::from_fn(|col| {
                    half::f16::from_f32(1.0f32 + col as f32 * 0.1f32).to_bits()
                }),
                scales_h: core::array::from_fn(|i| {
                    ((x * 7 + b * 11 + i * 3) % 256) as u16
                }),
                scales_l: core::array::from_fn(|i| {
                    ((x * 13 + b * 17 + i * 5) % 256) as u8
                }),
                qs: core::array::from_fn(|i| {
                    ((x * 17 + b * 13 + i * 7) % 256) as u8
                }),
            }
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
fn create_q8_k_input(nb: usize) -> Vec<BlockQ8_K> {
    (0..nb)
        .map(|i| BlockQ8_K {
            d: 1.0,
            qs: core::array::from_fn(|j| ((i * 17 + j * 3 + 5) % 256) as i8),
            bsums: core::array::from_fn(|j| ((i + j) % 100) as i16),
        })
        .collect()
}

#[cfg(target_arch = "aarch64")]
fn bench_gemv(name: &str, iterations: usize, f: impl Fn()) -> f64 {
    // Warmup
    for _ in 0..100 {
        f();
    }

    let start = Instant::now();
    for _ in 0..iterations {
        f();
    }
    let elapsed_ns = start.elapsed().as_nanos() as f64;
    elapsed_ns / iterations as f64
}

#[cfg(target_arch = "aarch64")]
fn main() {
    println!("=== Complete Interleaved GEMV/GEMM Benchmark ===\n");

    // GEMV: decode scenario (small batch)
    let gemv_out = 4096usize;
    let gemv_in = 4096usize;
    let gemv_iter = 3000usize;

    println!("=== INTERLEAVED GEMV (decode scenario) ===");
    println!(
        "Shape: {}x1 x {} (single vector x interleaved weights)\n",
        gemv_out, gemv_in
    );

    // Q4_0 variants
    println!("--- Q4_0 ---");
    {
        let nb = gemv_in / QK4_0;
        let nc4 = gemv_out / 4;
        let nc8 = gemv_out / 8;

        let w4 = create_q4_0x4_weights(nc4, nb);
        let w8 = create_q4_0x8_weights(nc8, nb);
        let inp = create_q8_0_input(nb);
        let mut out = vec![0.0f32; gemv_out];

        // 4x4
        let ns = bench_gemv("4x4", gemv_iter, || {
            gemv_q4_0_4x4_q8_0(&w4, &inp, &mut out, nb, nc4);
        });
        let gflops = 2.0 * gemv_out as f64 * gemv_in as f64 / (ns / 1e9) / 1e9;
        println!("  4x4:         {:8.1} GFLOPS", gflops);

        // 4x8
        let ns = bench_gemv("4x8", gemv_iter, || {
            gemv_q4_0_4x8_q8_0(&w4, &inp, &mut out, nb, nc4);
        });
        let gflops = 2.0 * gemv_out as f64 * gemv_in as f64 / (ns / 1e9) / 1e9;
        println!("  4x8:         {:8.1} GFLOPS", gflops);

        // 8x8
        let ns = bench_gemv("8x8", gemv_iter, || {
            gemv_q4_0_8x8_q8_0(&w8, &inp, &mut out, nb, nc8);
        });
        let gflops = 2.0 * gemv_out as f64 * gemv_in as f64 / (ns / 1e9) / 1e9;
        println!("  8x8:         {:8.1} GFLOPS", gflops);

        // 8x8 parallel
        let ns = bench_gemv("8x8 par", gemv_iter, || {
            gemv_q4_0_8x8_q8_0_parallel(&w8, &inp, &mut out, nb, nc8);
        });
        let gflops = 2.0 * gemv_out as f64 * gemv_in as f64 / (ns / 1e9) / 1e9;
        println!("  8x8 (par):   {:8.1} GFLOPS", gflops);
    }

    // Q8_0 variants (8-bit weights)
    println!("\n--- Q8_0 ---");
    {
        let nb = gemv_in / QK4_0;
        let nc4 = gemv_out / 4;
        let inp = create_q8_0_input(nb);
        let mut out = vec![0.0f32; gemv_out];

        // Create Q8_0 weights (same layout as Q4_0x4 but 8-bit)
        let w8: Vec<BlockQ4_0x4> = create_q4_0x4_weights(nc4, nb);

        // 4x4
        let ns = bench_gemv("4x4", gemv_iter, || {
            gemv_q8_0_4x4_q8_0(&w8, &inp, &mut out, nb, nc4);
        });
        let gflops = 2.0 * gemv_out as f64 * gemv_in as f64 / (ns / 1e9) / 1e9;
        println!("  4x4:         {:8.1} GFLOPS", gflops);

        // 4x8
        let ns = bench_gemv("4x8", gemv_iter, || {
            gemv_q8_0_4x8_q8_0(&w8, &inp, &mut out, nb, nc4);
        });
        let gflops = 2.0 * gemv_out as f64 * gemv_in as f64 / (ns / 1e9) / 1e9;
        println!("  4x8:         {:8.1} GFLOPS", gflops);
    }

    // Q4_K variants
    println!("\n--- Q4_K ---");
    {
        let nb = gemv_in / QK_K;
        let nc8 = gemv_out / 8;

        let w = create_q4_kx8_weights(nc8, nb);
        let inp = create_q8_k_input(nb);
        let mut out = vec![0.0f32; gemv_out];

        // 8x8
        let ns = bench_gemv("8x8", gemv_iter, || {
            gemv_q4_k_x8_q8_k(&w, &inp, &mut out, nb, nc8);
        });
        let gflops = 2.0 * gemv_out as f64 * gemv_in as f64 / (ns / 1e9) / 1e9;
        println!("  8x8:         {:8.1} GFLOPS", gflops);

        // 8x8 parallel
        let ns = bench_gemv("8x8 par", gemv_iter, || {
            gemv_q4_k_x8_q8_k_parallel(&w, &inp, &mut out, nb, nc8);
        });
        let gflops = 2.0 * gemv_out as f64 * gemv_in as f64 / (ns / 1e9) / 1e9;
        println!("  8x8 (par):   {:8.1} GFLOPS", gflops);
    }

    // Q5_K variants
    println!("\n--- Q5_K ---");
    {
        let nb = gemv_in / QK_K;
        let nc8 = gemv_out / 8;

        let w = create_q5_kx8_weights(nc8, nb);
        let inp = create_q8_k_input(nb);
        let mut out = vec![0.0f32; gemv_out];

        // 8x8
        let ns = bench_gemv("8x8", gemv_iter, || {
            gemv_q5_k_x8_q8_k(&w, &inp, &mut out, nb, nc8);
        });
        let gflops = 2.0 * gemv_out as f64 * gemv_in as f64 / (ns / 1e9) / 1e9;
        println!("  8x8:         {:8.1} GFLOPS", gflops);

        // 8x8 parallel
        let ns = bench_gemv("8x8 par", gemv_iter, || {
            gemv_q5_k_x8_q8_k_parallel(&w, &inp, &mut out, nb, nc8);
        });
        let gflops = 2.0 * gemv_out as f64 * gemv_in as f64 / (ns / 1e9) / 1e9;
        println!("  8x8 (par):   {:8.1} GFLOPS", gflops);
    }

    // Q6_K variants
    println!("\n--- Q6_K ---");
    {
        let nb = gemv_in / QK_K;
        let nc8 = gemv_out / 8;

        let w = create_q6_kx8_weights(nc8, nb);
        let inp = create_q8_k_input(nb);
        let mut out = vec![0.0f32; gemv_out];

        // 8x8
        let ns = bench_gemv("8x8", gemv_iter, || {
            gemv_q6_k_x8_q8_k(&w, &inp, &mut out, nb, nc8);
        });
        let gflops = 2.0 * gemv_out as f64 * gemv_in as f64 / (ns / 1e9) / 1e9;
        println!("  8x8:         {:8.1} GFLOPS", gflops);

        // 8x8 parallel
        let ns = bench_gemv("8x8 par", gemv_iter, || {
            gemv_q6_k_x8_q8_k_parallel(&w, &inp, &mut out, nb, nc8);
        });
        let gflops = 2.0 * gemv_out as f64 * gemv_in as f64 / (ns / 1e9) / 1e9;
        println!("  8x8 (par):   {:8.1} GFLOPS", gflops);
    }

    // IQ4_NL variants
    println!("\n--- IQ4_NL ---");
    {
        let nb = gemv_in / QK4_0;
        let nc4 = gemv_out / 4;
        let nc8 = gemv_out / 8;

        let w4 = create_q4_0x4_weights(nc4, nb);
        let w8 = create_q4_0x8_weights(nc8, nb);
        let inp = create_q8_0_input(nb);
        let mut out = vec![0.0f32; gemv_out];

        // 4x4
        let ns = bench_gemv("4x4", gemv_iter, || {
            gemv_iq4_nl_4x4_q8_0(&w4, &inp, &mut out, nb, nc4);
        });
        let gflops = 2.0 * gemv_out as f64 * gemv_in as f64 / (ns / 1e9) / 1e9;
        println!("  4x4:         {:8.1} GFLOPS", gflops);

        // 8x8 parallel
        let ns = bench_gemv("8x8 par", gemv_iter, || {
            gemv_iq4_nl_x8_q8_0_parallel(&w8, &inp, &mut out, nb, nc8);
        });
        let gflops = 2.0 * gemv_out as f64 * gemv_in as f64 / (ns / 1e9) / 1e9;
        println!("  8x8 (par):   {:8.1} GFLOPS", gflops);
    }

    // IQ4_XS variants
    println!("\n--- IQ4_XS ---");
    {
        let nb = gemv_in / QK_K;
        let nc8 = gemv_out / 8;

        // Create IQ4_XS weights
        let w = create_iq4xs_x8_weights(nc8, nb);
        let inp = create_q8_k_input(nb);
        let mut out = vec![0.0f32; gemv_out];

        // 8x8 parallel
        let ns = bench_gemv("8x8 par", gemv_iter, || unsafe {
            gemv_iq4_xs_x8_q8_k_parallel(&w, &inp, &mut out, nb, nc8);
        });
        let gflops = 2.0 * gemv_out as f64 * gemv_in as f64 / (ns / 1e9) / 1e9;
        println!("  8x8 (par):   {:8.1} GFLOPS", gflops);
    }

    // GEMM: prefill scenario (large batch)
    println!("\n\n=== GEMM (prefill scenario) ===");
    let gemm_rows = 8960usize;
    let gemm_cols = 1536usize;
    let gemm_batch = 512usize;
    let n_threads = 8;
    let gemm_iter = 5;

    println!(
        "Shape: {}x{} x {}x{} (weights x activations)",
        gemm_rows, gemm_cols, gemm_cols, gemm_batch
    );
    println!("Threads: {}\n", n_threads);

    // Q4_K GEMM
    println!("--- Q4_K ---");
    {
        let nb = gemm_cols / QK_K;
        let q4k_weight: Vec<u8> = (0..gemm_rows * nb * 144)
            .map(|i| ((i * 11 + 17) % 256) as u8)
            .collect();
        let input = create_q8_k_input(gemm_batch * nb);
        let mut output = vec![0.0f32; gemm_batch * gemm_rows];

        let start = Instant::now();
        for _ in 0..gemm_iter {
            let _ = mul_mat_q4_k(
                &q4k_weight,
                0,
                &input,
                &mut output,
                gemm_rows,
                gemm_cols,
                gemm_batch,
                n_threads,
            );
        }
        let ms = start.elapsed().as_millis() as f64 / gemm_iter as f64;
        let gflops =
            2.0 * gemm_rows as f64 * gemm_cols as f64 * gemm_batch as f64
                / (ms * 1e6);
        println!("  {:8.2} ms  {:8.1} GFLOPS", ms, gflops);
    }

    // Q5_K GEMM
    println!("\n--- Q5_K ---");
    {
        let nb = gemm_cols / QK_K;
        let q5k_weight: Vec<u8> = (0..gemm_rows * nb * 176)
            .map(|i| ((i * 7 + 13) % 256) as u8)
            .collect();
        let input = create_q8_k_input(gemm_batch * nb);
        let mut output = vec![0.0f32; gemm_batch * gemm_rows];

        let start = Instant::now();
        for _ in 0..gemm_iter {
            let _ = mul_mat_q5_k(
                &q5k_weight,
                0,
                &input,
                &mut output,
                gemm_rows,
                gemm_cols,
                gemm_batch,
                n_threads,
            );
        }
        let ms = start.elapsed().as_millis() as f64 / gemm_iter as f64;
        let gflops =
            2.0 * gemm_rows as f64 * gemm_cols as f64 * gemm_batch as f64
                / (ms * 1e6);
        println!("  {:8.2} ms  {:8.1} GFLOPS", ms, gflops);
    }

    // Q6_K GEMM
    println!("\n--- Q6_K ---");
    {
        let nb = gemm_cols / QK_K;
        let q6k_weight: Vec<u8> = (0..gemm_rows * nb * 210)
            .map(|i| ((i * 13 + 19) % 256) as u8)
            .collect();
        let input = create_q8_k_input(gemm_batch * nb);
        let mut output = vec![0.0f32; gemm_batch * gemm_rows];

        let start = Instant::now();
        for _ in 0..gemm_iter {
            let _ = mul_mat_q6_k(
                &q6k_weight,
                0,
                &input,
                &mut output,
                gemm_rows,
                gemm_cols,
                gemm_batch,
                n_threads,
            );
        }
        let ms = start.elapsed().as_millis() as f64 / gemm_iter as f64;
        let gflops =
            2.0 * gemm_rows as f64 * gemm_cols as f64 * gemm_batch as f64
                / (ms * 1e6);
        println!("  {:8.2} ms  {:8.1} GFLOPS", ms, gflops);
    }

    // Q4_0 GEMM
    println!("\n--- Q4_0 ---");
    {
        let nb = gemm_cols / QK4_0;
        let q40_weight: Vec<u8> = (0..gemm_rows * nb * 18)
            .map(|i| ((i * 11 + 17) % 256) as u8)
            .collect();
        let input = create_q8_0_input(gemm_batch * nb);
        let mut output = vec![0.0f32; gemm_batch * gemm_rows];

        let start = Instant::now();
        for _ in 0..gemm_iter {
            let _ = mul_mat_q4_0(
                &q40_weight,
                0,
                &input,
                &mut output,
                gemm_rows,
                gemm_cols,
                gemm_batch,
                n_threads,
            );
        }
        let ms = start.elapsed().as_millis() as f64 / gemm_iter as f64;
        let gflops =
            2.0 * gemm_rows as f64 * gemm_cols as f64 * gemm_batch as f64
                / (ms * 1e6);
        println!("  {:8.2} ms  {:8.1} GFLOPS", ms, gflops);
    }

    // IQ4_XS GEMM
    println!("\n--- IQ4_XS ---");
    {
        let nb = gemm_cols / QK_K;
        let iq4xs_weight: Vec<u8> = (0..gemm_rows * nb * 128)
            .map(|i| ((i * 17 + 23) % 256) as u8)
            .collect();
        let input = create_q8_k_input(gemm_batch * nb);
        let mut output = vec![0.0f32; gemm_batch * gemm_rows];

        let start = Instant::now();
        for _ in 0..gemm_iter {
            let _ = mul_mat_iq4_xs(
                &iq4xs_weight,
                0,
                &input,
                &mut output,
                gemm_rows,
                gemm_cols,
                gemm_batch,
                n_threads,
            );
        }
        let ms = start.elapsed().as_millis() as f64 / gemm_iter as f64;
        let gflops =
            2.0 * gemm_rows as f64 * gemm_cols as f64 * gemm_batch as f64
                / (ms * 1e6);
        println!("  {:8.2} ms  {:8.1} GFLOPS", ms, gflops);
    }

    // IQ4_NL GEMM
    println!("\n--- IQ4_NL ---");
    {
        let nb = gemm_cols / QK4_0;
        let iq4nl_weight: Vec<u8> = (0..gemm_rows * nb * 18)
            .map(|i| ((i * 17 + 23) % 256) as u8)
            .collect();
        let input = create_q8_0_input(gemm_batch * nb);
        let mut output = vec![0.0f32; gemm_batch * gemm_rows];

        let start = Instant::now();
        for _ in 0..gemm_iter {
            let _ = mul_mat_iq4_nl(
                &iq4nl_weight,
                0,
                &input,
                &mut output,
                gemm_rows,
                gemm_cols,
                gemm_batch,
                n_threads,
            );
        }
        let ms = start.elapsed().as_millis() as f64 / gemm_iter as f64;
        let gflops =
            2.0 * gemm_rows as f64 * gemm_cols as f64 * gemm_batch as f64
                / (ms * 1e6);
        println!("  {:8.2} ms  {:8.1} GFLOPS", ms, gflops);
    }

    println!("\n\n=== Summary ===");
    println!("All interleaved GEMV and GEMM variants tested:");
    println!("  Q4_0:  4x4, 4x8, 8x8, 8x8-parallel");
    println!("  Q8_0:  4x4, 4x8");
    println!("  Q4_K:  8x8, 8x8-parallel");
    println!("  Q5_K:  8x8, 8x8-parallel");
    println!("  Q6_K:  8x8, 8x8-parallel");
    println!("  IQ4_NL: 4x4, 8x8-parallel");
    println!("  IQ4_XS: 8x8-parallel");
    println!("\nGEMM: Q4_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL");
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

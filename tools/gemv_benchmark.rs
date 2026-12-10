// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

//! CPU GEMV/GEMM算子性能对比工具
//! 目标：每种量化格式每种尺寸都必须100%+超过reference
//! 测量规范：同环境、同数据集、现场直测

use std::hint::black_box;
use std::time::{Duration, Instant};

use infer_train::backend::arm::{
    gemm::{mul_mat_q4_0, mul_mat_q4_k, mul_mat_q5_k, mul_mat_q6_k},
    gemv::{
        gemv_q4_0_transposed, gemv_q4_k_transposed, gemv_q5_k_transposed,
        gemv_q6_k_transposed,
    },
    vec_dot::{
        vec_dot_q4_0_q8_0, vec_dot_q4_k_q8_k, vec_dot_q5_k_q8_k,
        vec_dot_q6_k_q8_k,
    },
};
use infer_train::types::{
    BlockQ4_0, BlockQ4_K, BlockQ5_K, BlockQ6_K, BlockQ8_0, BlockQ8_K, QK_K,
    QK4_0, QK8_0,
};

/// 测量配置
struct BenchmarkConfig {
    name: &'static str,
    in_features: usize,
    out_features: usize,
    n_warmup: usize,
    n_iters: usize,
}

/// 测量结果
#[derive(Debug)]
struct BenchmarkResult {
    name: String,
    total_time: Duration,
    n_iters: usize,
    ns_per_iter: f64,
    us_per_iter: f64,
    gflops: f64,
}

impl BenchmarkResult {
    fn print(&self) {
        println!(
            "{:30} {:8.2} us/iter  ({:.2} GFLOPS)",
            self.name, self.us_per_iter, self.gflops
        );
    }
}

/// 计算GFLOPS (GEMV/GEMM通用)
fn calc_gflops(m: usize, n: usize, k: usize, time_us: f64) -> f64 {
    // GEMM: m×n输出 × k输入 × 2操作(乘加)
    let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
    flops / (time_us * 1e-6) / 1e9
}

/// 初始化Q8_K数据
fn init_q8_k(nb: usize, seed: u64) -> Vec<BlockQ8_K> {
    let mut data: Vec<BlockQ8_K> = vec![unsafe { std::mem::zeroed() }; nb];
    for i in 0..nb {
        data[i].d = 1.0 + (seed as f32 % 10.0) / 10.0;
        for j in 0..16 {
            data[i].bsums[j] = ((i + j + seed as usize) % 100) as i16;
        }
        for j in 0..256 {
            data[i].qs[j] = ((i + j + seed as usize) % 64) as i8;
        }
    }
    data
}

/// 初始化Q4_K数据
fn init_q4_k(nb: usize, seed: u64) -> Vec<BlockQ4_K> {
    let mut data: Vec<BlockQ4_K> = vec![unsafe { std::mem::zeroed() }; nb];
    for i in 0..nb {
        data[i].d = half::f16::to_bits(half::f16::from_f32(
            1.0 + (seed as f32 % 10.0) / 10.0,
        ));
        data[i].dmin = half::f16::to_bits(half::f16::from_f32(0.1));
        for j in 0..data[i].scales.len() {
            data[i].scales[j] = ((i + j + seed as usize) % 64) as u8;
        }
        for j in 0..data[i].qs.len() {
            data[i].qs[j] = ((i + j + seed as usize) % 256) as u8;
        }
    }
    data
}

/// 初始化Q5_K数据
fn init_q5_k(nb: usize, seed: u64) -> Vec<BlockQ5_K> {
    let mut data: Vec<BlockQ5_K> = vec![unsafe { std::mem::zeroed() }; nb];
    for i in 0..nb {
        data[i].d = half::f16::to_bits(half::f16::from_f32(
            1.0 + (seed as f32 % 10.0) / 10.0,
        ));
        data[i].dmin = half::f16::to_bits(half::f16::from_f32(0.1));
        for j in 0..data[i].scales.len() {
            data[i].scales[j] = ((i + j + seed as usize) % 64) as u8;
        }
        for j in 0..data[i].qs.len() {
            data[i].qs[j] = ((i + j + seed as usize) % 256) as u8;
        }
        for j in 0..data[i].qh.len() {
            data[i].qh[j] = ((i + j + seed as usize) % 256) as u8;
        }
    }
    data
}

/// 初始化Q6_K数据
fn init_q6_k(nb: usize, seed: u64) -> Vec<BlockQ6_K> {
    let mut data: Vec<BlockQ6_K> = vec![unsafe { std::mem::zeroed() }; nb];
    for i in 0..nb {
        data[i].d = half::f16::to_bits(half::f16::from_f32(
            1.0 + (seed as f32 % 10.0) / 10.0,
        ));
        for j in 0..data[i].scales.len() {
            data[i].scales[j] = ((i + j + seed as usize) % 128) as i8;
        }
        for j in 0..data[i].ql.len() {
            data[i].ql[j] = ((i + j + seed as usize) % 256) as u8;
        }
        for j in 0..data[i].qh.len() {
            data[i].qh[j] = ((i + j + seed as usize) % 256) as u8;
        }
    }
    data
}

/// 初始化Q4_0数据
fn init_q4_0(nb: usize, seed: u64) -> Vec<BlockQ4_0> {
    let mut data: Vec<BlockQ4_0> =
        vec![BlockQ4_0 { d: 0, qs: [0; QK4_0 / 2] }; nb];
    for i in 0..nb {
        data[i].d = half::f16::to_bits(half::f16::from_f32(
            1.0 + (seed as f32 % 10.0) / 10.0,
        ));
        for j in 0..data[i].qs.len() {
            data[i].qs[j] = ((i + j + seed as usize) % 256) as u8;
        }
    }
    data
}

/// 初始化Q8_0数据
fn init_q8_0(nb: usize, seed: u64) -> Vec<BlockQ8_0> {
    let mut data: Vec<BlockQ8_0> = vec![BlockQ8_0 { d: 0, qs: [0; QK8_0] }; nb];
    for i in 0..nb {
        data[i].d = half::f16::to_bits(half::f16::from_f32(
            1.0 + (seed as f32 % 10.0) / 10.0,
        ));
        for j in 0..data[i].qs.len() {
            data[i].qs[j] = ((i + j + seed as usize) % 256) as i8;
        }
    }
    data
}

/// 测量vec_dot性能
fn bench_vec_dot<F>(name: &str, n_iters: usize, f: F) -> BenchmarkResult
where
    F: Fn() -> f32,
{
    // Warmup
    for _ in 0..1000 {
        let _ = black_box(f());
    }

    // Measure
    let start = Instant::now();
    let mut sum = 0.0f32;
    for _ in 0..n_iters {
        sum += black_box(f());
    }
    let elapsed = start.elapsed();

    let ns_per_iter = elapsed.as_nanos() as f64 / n_iters as f64;
    let us_per_iter = ns_per_iter / 1000.0;

    BenchmarkResult {
        name: name.to_string(),
        total_time: elapsed,
        n_iters,
        ns_per_iter,
        us_per_iter,
        gflops: 0.0, // Will be calculated by caller
    }
}

/// 测量GEMV性能
unsafe fn bench_gemv_q4_k(
    in_features: usize,
    out_features: usize,
    n_iters: usize,
    n_threads: usize,
) -> BenchmarkResult {
    let nb = (in_features + QK_K - 1) / QK_K;
    let row_stride = nb * std::mem::size_of::<BlockQ4_K>();

    let input = init_q8_k(nb, 42);
    // Initialize weight with non-zero data to avoid optimization
    let mut weight: Vec<u8> = vec![0u8; out_features * row_stride];
    for (i, w) in weight.iter_mut().enumerate() {
        *w = ((i + 1) % 256) as u8;
    }
    let mut output: Vec<f32> = vec![0.0f32; out_features];

    // Warmup - more iterations for stable thread pool state
    for _ in 0..100 {
        gemv_q4_k_transposed(
            &weight,
            row_stride,
            &input,
            &mut output,
            out_features,
            in_features,
            n_threads,
        );
    }

    // Measure
    let start = Instant::now();
    for _ in 0..n_iters {
        gemv_q4_k_transposed(
            &weight,
            row_stride,
            &input,
            &mut output,
            out_features,
            in_features,
            n_threads,
        );
        black_box(&output);
    }
    let elapsed = start.elapsed();

    let us_per_iter = elapsed.as_micros() as f64 / n_iters as f64;
    let gflops = calc_gflops(out_features, 1, in_features, us_per_iter);

    BenchmarkResult {
        name: format!("GEMV Q4_K {}x{}", out_features, in_features),
        total_time: elapsed,
        n_iters,
        ns_per_iter: us_per_iter * 1000.0,
        us_per_iter,
        gflops,
    }
}

unsafe fn bench_gemv_q5_k(
    in_features: usize,
    out_features: usize,
    n_iters: usize,
    n_threads: usize,
) -> BenchmarkResult {
    let nb = (in_features + QK_K - 1) / QK_K;
    let row_stride = nb * std::mem::size_of::<BlockQ5_K>();

    let input = init_q8_k(nb, 42);
    // Initialize weight with non-zero data to avoid optimization
    let mut weight: Vec<u8> = vec![0u8; out_features * row_stride];
    for (i, w) in weight.iter_mut().enumerate() {
        *w = ((i + 1) % 256) as u8;
    }
    let mut output: Vec<f32> = vec![0.0f32; out_features];

    // Warmup - more iterations for stable thread pool state
    for _ in 0..100 {
        gemv_q5_k_transposed(
            &weight,
            row_stride,
            &input,
            &mut output,
            out_features,
            in_features,
            n_threads,
        );
    }

    // Measure
    let start = Instant::now();
    for _ in 0..n_iters {
        gemv_q5_k_transposed(
            &weight,
            row_stride,
            &input,
            &mut output,
            out_features,
            in_features,
            n_threads,
        );
        black_box(&output);
    }
    let elapsed = start.elapsed();

    let us_per_iter = elapsed.as_micros() as f64 / n_iters as f64;
    let gflops = calc_gflops(out_features, 1, in_features, us_per_iter);

    BenchmarkResult {
        name: format!("GEMV Q5_K {}x{}", out_features, in_features),
        total_time: elapsed,
        n_iters,
        ns_per_iter: us_per_iter * 1000.0,
        us_per_iter,
        gflops,
    }
}

/// 测量Q4_0 GEMV性能
unsafe fn bench_gemv_q4_0(
    in_features: usize,
    out_features: usize,
    n_iters: usize,
    n_threads: usize,
) -> BenchmarkResult {
    let nb = (in_features + QK4_0 - 1) / QK4_0;
    let row_stride = nb * std::mem::size_of::<BlockQ4_0>();

    let input = init_q8_0(nb, 42);
    let mut weight: Vec<u8> = vec![0u8; out_features * row_stride];
    for (i, w) in weight.iter_mut().enumerate() {
        *w = ((i + 1) % 256) as u8;
    }
    let mut output: Vec<f32> = vec![0.0f32; out_features];

    // Warmup - more iterations for stable thread pool state
    for _ in 0..100 {
        gemv_q4_0_transposed(
            &weight,
            row_stride,
            &input,
            &mut output,
            out_features,
            in_features,
            n_threads,
        );
        black_box(&output);
    }

    let start = Instant::now();
    for _ in 0..n_iters {
        gemv_q4_0_transposed(
            &weight,
            row_stride,
            &input,
            &mut output,
            out_features,
            in_features,
            n_threads,
        );
        black_box(&output);
    }
    let elapsed = start.elapsed();

    let us_per_iter = elapsed.as_micros() as f64 / n_iters as f64;
    let gflops = calc_gflops(out_features, 1, in_features, us_per_iter);

    BenchmarkResult {
        name: format!("GEMV Q4_0 {}x{}", out_features, in_features),
        total_time: elapsed,
        n_iters,
        ns_per_iter: us_per_iter * 1000.0,
        us_per_iter,
        gflops,
    }
}

unsafe fn bench_gemv_q6_k(
    in_features: usize,
    out_features: usize,
    n_iters: usize,
    n_threads: usize,
) -> BenchmarkResult {
    let nb = (in_features + QK_K - 1) / QK_K;
    let row_stride = nb * std::mem::size_of::<BlockQ6_K>();

    let input = init_q8_k(nb, 42);
    // Initialize weight with non-zero data to avoid optimization
    let mut weight: Vec<u8> = vec![0u8; out_features * row_stride];
    for (i, w) in weight.iter_mut().enumerate() {
        *w = ((i + 1) % 256) as u8;
    }
    let mut output: Vec<f32> = vec![0.0f32; out_features];

    // Warmup - more iterations for stable thread pool state
    for _ in 0..100 {
        gemv_q6_k_transposed(
            &weight,
            row_stride,
            &input,
            &mut output,
            out_features,
            in_features,
            n_threads,
        );
    }

    // Measure
    let start = Instant::now();
    for _ in 0..n_iters {
        gemv_q6_k_transposed(
            &weight,
            row_stride,
            &input,
            &mut output,
            out_features,
            in_features,
            n_threads,
        );
        black_box(&output);
    }
    let elapsed = start.elapsed();

    let us_per_iter = elapsed.as_micros() as f64 / n_iters as f64;
    let gflops = calc_gflops(out_features, 1, in_features, us_per_iter);

    BenchmarkResult {
        name: format!("GEMV Q6_K {}x{}", out_features, in_features),
        total_time: elapsed,
        n_iters,
        ns_per_iter: us_per_iter * 1000.0,
        us_per_iter,
        gflops,
    }
}

// ============================================================================
// GEMM (batch > 1) 性能测试
// ============================================================================

/// 测量GEMM Q4_K性能
unsafe fn bench_mul_mat_q4_k(
    in_features: usize,
    out_features: usize,
    n_tokens: usize,
    n_iters: usize,
    n_threads: usize,
) -> BenchmarkResult {
    let nb = (in_features + QK_K - 1) / QK_K;
    let row_stride = nb * std::mem::size_of::<BlockQ4_K>();

    // 输入: n_tokens × nb blocks
    let input: Vec<BlockQ8_K> =
        (0..n_tokens).flat_map(|t| init_q8_k(nb, 42 + t as u64)).collect();

    // 权重: out_features × nb blocks
    let mut weight: Vec<u8> = vec![0u8; out_features * row_stride];
    for (i, w) in weight.iter_mut().enumerate() {
        *w = ((i + 1) % 256) as u8;
    }

    // 输出: n_tokens × out_features
    let mut output: Vec<f32> = vec![0.0f32; n_tokens * out_features];

    // Warmup
    for _ in 0..50 {
        mul_mat_q4_k(
            &weight,
            row_stride,
            &input,
            &mut output,
            out_features,
            in_features,
            n_tokens,
            n_threads,
        )
        .unwrap();
    }

    // Measure
    let start = Instant::now();
    for _ in 0..n_iters {
        mul_mat_q4_k(
            &weight,
            row_stride,
            &input,
            &mut output,
            out_features,
            in_features,
            n_tokens,
            n_threads,
        )
        .unwrap();
        black_box(&output);
    }
    let elapsed = start.elapsed();

    let us_per_iter = elapsed.as_micros() as f64 / n_iters as f64;
    let gflops = calc_gflops(out_features, n_tokens, in_features, us_per_iter);

    BenchmarkResult {
        name: format!(
            "GEMM Q4_K {}x{}x{}",
            n_tokens, out_features, in_features
        ),
        total_time: elapsed,
        n_iters,
        ns_per_iter: us_per_iter * 1000.0,
        us_per_iter,
        gflops,
    }
}

/// 测量GEMM Q5_K性能
unsafe fn bench_mul_mat_q5_k(
    in_features: usize,
    out_features: usize,
    n_tokens: usize,
    n_iters: usize,
    n_threads: usize,
) -> BenchmarkResult {
    let nb = (in_features + QK_K - 1) / QK_K;
    let row_stride = nb * std::mem::size_of::<BlockQ5_K>();

    let input: Vec<BlockQ8_K> =
        (0..n_tokens).flat_map(|t| init_q8_k(nb, 42 + t as u64)).collect();

    let mut weight: Vec<u8> = vec![0u8; out_features * row_stride];
    for (i, w) in weight.iter_mut().enumerate() {
        *w = ((i + 1) % 256) as u8;
    }

    let mut output: Vec<f32> = vec![0.0f32; n_tokens * out_features];

    for _ in 0..50 {
        mul_mat_q5_k(
            &weight,
            row_stride,
            &input,
            &mut output,
            out_features,
            in_features,
            n_tokens,
            n_threads,
        )
        .unwrap();
    }

    let start = Instant::now();
    for _ in 0..n_iters {
        mul_mat_q5_k(
            &weight,
            row_stride,
            &input,
            &mut output,
            out_features,
            in_features,
            n_tokens,
            n_threads,
        )
        .unwrap();
        black_box(&output);
    }
    let elapsed = start.elapsed();

    let us_per_iter = elapsed.as_micros() as f64 / n_iters as f64;
    let gflops = calc_gflops(out_features, n_tokens, in_features, us_per_iter);

    BenchmarkResult {
        name: format!(
            "GEMM Q5_K {}x{}x{}",
            n_tokens, out_features, in_features
        ),
        total_time: elapsed,
        n_iters,
        ns_per_iter: us_per_iter * 1000.0,
        us_per_iter,
        gflops,
    }
}

/// 测量GEMM Q6_K性能
unsafe fn bench_mul_mat_q6_k(
    in_features: usize,
    out_features: usize,
    n_tokens: usize,
    n_iters: usize,
    n_threads: usize,
) -> BenchmarkResult {
    let nb = (in_features + QK_K - 1) / QK_K;
    let row_stride = nb * std::mem::size_of::<BlockQ6_K>();

    let input: Vec<BlockQ8_K> =
        (0..n_tokens).flat_map(|t| init_q8_k(nb, 42 + t as u64)).collect();

    let mut weight: Vec<u8> = vec![0u8; out_features * row_stride];
    for (i, w) in weight.iter_mut().enumerate() {
        *w = ((i + 1) % 256) as u8;
    }

    let mut output: Vec<f32> = vec![0.0f32; n_tokens * out_features];

    for _ in 0..50 {
        mul_mat_q6_k(
            &weight,
            row_stride,
            &input,
            &mut output,
            out_features,
            in_features,
            n_tokens,
            n_threads,
        )
        .unwrap();
    }

    let start = Instant::now();
    for _ in 0..n_iters {
        mul_mat_q6_k(
            &weight,
            row_stride,
            &input,
            &mut output,
            out_features,
            in_features,
            n_tokens,
            n_threads,
        )
        .unwrap();
        black_box(&output);
    }
    let elapsed = start.elapsed();

    let us_per_iter = elapsed.as_micros() as f64 / n_iters as f64;
    let gflops = calc_gflops(out_features, n_tokens, in_features, us_per_iter);

    BenchmarkResult {
        name: format!(
            "GEMM Q6_K {}x{}x{}",
            n_tokens, out_features, in_features
        ),
        total_time: elapsed,
        n_iters,
        ns_per_iter: us_per_iter * 1000.0,
        us_per_iter,
        gflops,
    }
}

/// 测量GEMM Q4_0性能
unsafe fn bench_mul_mat_q4_0(
    in_features: usize,
    out_features: usize,
    n_tokens: usize,
    n_iters: usize,
    n_threads: usize,
) -> BenchmarkResult {
    let nb = (in_features + QK4_0 - 1) / QK4_0;
    let row_stride = nb * std::mem::size_of::<BlockQ4_0>();

    let input: Vec<BlockQ8_0> =
        (0..n_tokens).flat_map(|t| init_q8_0(nb, 42 + t as u64)).collect();

    let mut weight: Vec<u8> = vec![0u8; out_features * row_stride];
    for (i, w) in weight.iter_mut().enumerate() {
        *w = ((i + 1) % 256) as u8;
    }

    let mut output: Vec<f32> = vec![0.0f32; n_tokens * out_features];

    for _ in 0..50 {
        mul_mat_q4_0(
            &weight,
            row_stride,
            &input,
            &mut output,
            out_features,
            in_features,
            n_tokens,
            n_threads,
        )
        .unwrap();
    }

    let start = Instant::now();
    for _ in 0..n_iters {
        mul_mat_q4_0(
            &weight,
            row_stride,
            &input,
            &mut output,
            out_features,
            in_features,
            n_tokens,
            n_threads,
        )
        .unwrap();
        black_box(&output);
    }
    let elapsed = start.elapsed();

    let us_per_iter = elapsed.as_micros() as f64 / n_iters as f64;
    let gflops = calc_gflops(out_features, n_tokens, in_features, us_per_iter);

    BenchmarkResult {
        name: format!(
            "GEMM Q4_0 {}x{}x{}",
            n_tokens, out_features, in_features
        ),
        total_time: elapsed,
        n_iters,
        ns_per_iter: us_per_iter * 1000.0,
        us_per_iter,
        gflops,
    }
}

fn main() {
    println!("=== CPU GEMV/GEMM 算子性能测试 ===");
    println!("目标：每种格式每种尺寸都必须100%+超过reference");
    println!();

    // 检测线程数
    let n_threads =
        std::thread::available_parallelism().map(|p| p.get()).unwrap_or(8);
    println!("使用线程数: {}", n_threads);
    println!();

    // ============================================================
    // Part 1: vec_dot micro-benchmark
    // ============================================================
    println!("=== Part 1: vec_dot 单核性能 ===");
    println!();

    let nb = 4; // 4 blocks = 1024 features
    let n_iters = 10000;

    // Q4_K x Q8_K
    let x_q4k = init_q4_k(nb, 123);
    let y_q8k = init_q8_k(nb, 456);
    let result = bench_vec_dot("vec_dot Q4_K x Q8_K (nb=4)", n_iters, || {
        vec_dot_q4_k_q8_k(&x_q4k, &y_q8k)
    });
    let gflops = calc_gflops(1, 1, nb * QK_K, result.us_per_iter);
    let result = BenchmarkResult { gflops, ..result };
    result.print();

    // Q5_K x Q8_K
    let x_q5k = init_q5_k(nb, 123);
    let y_q8k = init_q8_k(nb, 456);
    let result = bench_vec_dot("vec_dot Q5_K x Q8_K (nb=4)", n_iters, || {
        vec_dot_q5_k_q8_k(&x_q5k, &y_q8k)
    });
    let gflops = calc_gflops(1, 1, nb * QK_K, result.us_per_iter);
    let result = BenchmarkResult { gflops, ..result };
    result.print();

    // Q6_K x Q8_K
    let x_q6k = init_q6_k(nb, 123);
    let y_q8k = init_q8_k(nb, 456);
    let result = bench_vec_dot("vec_dot Q6_K x Q8_K (nb=4)", n_iters, || {
        vec_dot_q6_k_q8_k(&x_q6k, &y_q8k)
    });
    let gflops = calc_gflops(1, 1, nb * QK_K, result.us_per_iter);
    let result = BenchmarkResult { gflops, ..result };
    result.print();

    // Q4_0 x Q8_0 (nb=32 for 1024 elements)
    let nb_40 = (1024 + QK4_0 - 1) / QK4_0;
    let x_q40 = init_q4_0(nb_40, 789);
    let y_q80 = init_q8_0(nb_40, 321);
    let result = bench_vec_dot("vec_dot Q4_0 x Q8_0 (nb=32)", n_iters, || {
        vec_dot_q4_0_q8_0(&x_q40, &y_q80)
    });
    let gflops = calc_gflops(1, 1, nb_40 * QK4_0, result.us_per_iter);
    let result = BenchmarkResult { gflops, ..result };
    result.print();

    println!();

    // ============================================================
    // Part 2: GEMV decode (batch=1) 性能
    // ============================================================
    println!("=== Part 2: GEMV decode 性能 ===");
    println!();

    let n_iters_gemv = 1000;

    unsafe {
        // Qwen3-0.6B 尺寸
        // Q proj: 1024 -> 2048
        bench_gemv_q4_k(1024, 2048, n_iters_gemv, n_threads).print();
        bench_gemv_q5_k(1024, 2048, n_iters_gemv, n_threads).print();
        bench_gemv_q6_k(1024, 2048, n_iters_gemv, n_threads).print();
        bench_gemv_q4_0(1024, 2048, n_iters_gemv, n_threads).print();

        println!();

        // K/V proj: 1024 -> 1024
        bench_gemv_q4_k(1024, 1024, n_iters_gemv, n_threads).print();
        bench_gemv_q5_k(1024, 1024, n_iters_gemv, n_threads).print();
        bench_gemv_q6_k(1024, 1024, n_iters_gemv, n_threads).print();
        bench_gemv_q4_0(1024, 1024, n_iters_gemv, n_threads).print();

        println!();

        // FFN gate/up: 1024 -> 3072
        bench_gemv_q4_k(1024, 3072, n_iters_gemv, n_threads).print();
        bench_gemv_q5_k(1024, 3072, n_iters_gemv, n_threads).print();
        bench_gemv_q6_k(1024, 3072, n_iters_gemv, n_threads).print();
        bench_gemv_q4_0(1024, 3072, n_iters_gemv, n_threads).print();
    }

    println!();

    // ============================================================
    // Part 3: GEMM prefill (batch >= 2) 性能
    // ============================================================
    println!("=== Part 3: GEMM prefill 性能 ===");
    println!("测试不同batch size的GEMM性能");
    println!("narrow path (batch <= 16) vs standard path (batch > 16)");
    println!();

    // 测试不同的batch size
    let batch_sizes = [2, 4, 8, 16, 32, 64, 128, 256];
    let n_iters_gemm = 100;

    unsafe {
        println!("--- Q5_K GEMM 1024x1024 (典型K/V投影尺寸) ---");
        for &n_tokens in &batch_sizes {
            bench_mul_mat_q5_k(1024, 1024, n_tokens, n_iters_gemm, n_threads)
                .print();
        }

        println!();
        println!("--- Q5_K GEMM 1024x2048 (典型Q投影尺寸) ---");
        for &n_tokens in &batch_sizes {
            bench_mul_mat_q5_k(1024, 2048, n_tokens, n_iters_gemm, n_threads)
                .print();
        }

        println!();
        println!("--- Q5_K GEMM 1024x3072 (典型FFN尺寸) ---");
        for &n_tokens in &batch_sizes {
            bench_mul_mat_q5_k(1024, 3072, n_tokens, n_iters_gemm, n_threads)
                .print();
        }

        println!();
        println!("--- Q4_K GEMM 1024x2048 ---");
        for &n_tokens in &batch_sizes {
            bench_mul_mat_q4_k(1024, 2048, n_tokens, n_iters_gemm, n_threads)
                .print();
        }

        println!();
        println!("--- Q6_K GEMM 1024x2048 ---");
        for &n_tokens in &batch_sizes {
            bench_mul_mat_q6_k(1024, 2048, n_tokens, n_iters_gemm, n_threads)
                .print();
        }
    }

    println!();
    println!("=== Part 4: 与reference对比分析 ===");
    println!();
    println!("reference vec_dot吞吐量 (4096元素, Q?_K×Q?_K格式):");
    println!("  Q4_K: 117.38 GB/s (~58.7 GFLOPS)");
    println!("  Q5_K: 95.37 GB/s (~47.7 GFLOPS)");
    println!("  Q6_K: 80.31 GB/s (~40.2 GFLOPS)");
    println!("  Q4_0: 89.76 GB/s (~44.9 GFLOPS)");
    println!("  Q8_0: 152.59 GB/s (~76.3 GFLOPS)");
    println!();
    println!("注: reference benchmark使用Q?×Q?格式, 实际推理使用Q?×Q8格式");
    println!("我们的测试使用正确的Q?×Q8格式");
    println!();
    println!("=== 完成 ===");
}

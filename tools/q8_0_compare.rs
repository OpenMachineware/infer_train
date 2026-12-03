// Compare scalar vs SIMD Q8_0 vec_dot performance
use std::hint::black_box;
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::types::*;

#[cfg(target_arch = "aarch64")]
fn fp16_to_fp32(h: u16) -> f32 {
    half::f16::from_bits(h).to_f32()
}

// Scalar version (original implementation)
#[cfg(target_arch = "aarch64")]
fn vec_dot_q8_0_scalar(x: &[BlockQ8_0], y: &[BlockQ8_0]) -> f32 {
    let nb = x.len();
    let mut sum = 0.0f32;
    for i in 0..nb {
        let x_i = &x[i];
        let y_i = &y[i];
        let dx = fp16_to_fp32(x_i.d);
        let dy = fp16_to_fp32(y_i.d);
        let mut dot = 0i32;
        for j in 0..32 {
            dot += (x_i.qs[j] as i32) * (y_i.qs[j] as i32);
        }
        sum += (dot as f32) * dx * dy;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
fn bench_scalar(x: &[BlockQ8_0], y: &[BlockQ8_0], reps: usize) -> f64 {
    let start = Instant::now();
    let mut sum = 0.0f32;
    for _ in 0..reps {
        sum = black_box(sum + vec_dot_q8_0_scalar(black_box(x), black_box(y)));
    }
    let elapsed = start.elapsed().as_secs_f64();
    black_box(sum);
    elapsed / reps as f64 * 1e6
}

#[cfg(target_arch = "aarch64")]
fn bench_simd(x: &[BlockQ8_0], y: &[BlockQ8_0], reps: usize) -> f64 {
    use infer_train::backend::arm::vec_dot::vec_dot_q8_0;
    let start = Instant::now();
    let mut sum = 0.0f32;
    for _ in 0..reps {
        sum = black_box(sum + vec_dot_q8_0(black_box(x), black_box(y)));
    }
    let elapsed = start.elapsed().as_secs_f64();
    black_box(sum);
    elapsed / reps as f64 * 1e6
}

fn main() {
    #[cfg(target_arch = "aarch64")]
    {
        println!("=== Q8_0 Scalar vs SIMD Comparison ===\n");

        let n_blocks = 256;
        let reps = 10000;

        // Create test data
        let x: Vec<BlockQ8_0> = (0..n_blocks)
            .map(|i| {
                let mut qs = [0i8; 32];
                for j in 0..32 {
                    qs[j] = ((i * 32 + j) % 127) as i8;
                }
                BlockQ8_0 {
                    d: half::f16::to_bits(half::f16::from_f32(0.5)),
                    qs,
                }
            })
            .collect();

        let y: Vec<BlockQ8_0> = (0..n_blocks)
            .map(|i| {
                let mut qs = [0i8; 32];
                for j in 0..32 {
                    qs[j] = ((i * 32 + j + 64) % 127) as i8;
                }
                BlockQ8_0 {
                    d: half::f16::to_bits(half::f16::from_f32(0.3)),
                    qs,
                }
            })
            .collect();

        // Verify correctness
        let scalar_result = vec_dot_q8_0_scalar(&x, &y);
        let simd_result =
            infer_train::backend::arm::vec_dot::vec_dot_q8_0(&x, &y);
        println!("Scalar result: {}", scalar_result);
        println!("SIMD result:   {}", simd_result);
        println!("Difference:    {}\n", (scalar_result - simd_result).abs());

        // Benchmark
        let scalar_time = bench_scalar(&x, &y, reps);
        let simd_time = bench_simd(&x, &y, reps);

        let k = n_blocks * 32;
        println!("n_blocks: {}, K = {} elements\n", n_blocks, k);
        println!(
            "Scalar: {:.3} us, ns/elem: {:.2}",
            scalar_time,
            scalar_time * 1000.0 / k as f64
        );
        println!(
            "SIMD:   {:.3} us, ns/elem: {:.2}",
            simd_time,
            simd_time * 1000.0 / k as f64
        );
        println!("Speedup: {:.2}x", scalar_time / simd_time);
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        println!("This benchmark only runs on aarch64");
    }
}

use infer_train::backend::arm::vec_dot::vec_dot_q4_k_q8_k;
use infer_train::types::{BlockQ4_K, BlockQ8_K};
use std::hint::black_box;
use std::time::Instant;

fn main() {
    let nb = 4; // 4 blocks = 1024 features
    let n_iters = 10000;

    // Create test data with random-ish values
    let mut x: Vec<BlockQ4_K> = vec![unsafe { std::mem::zeroed() }; nb];
    let mut y: Vec<BlockQ8_K> = vec![unsafe { std::mem::zeroed() }; nb];

    // Initialize with non-zero values
    for i in 0..nb {
        x[i].d = half::f16::to_bits(half::f16::from_f32(1.0));
        x[i].dmin = half::f16::to_bits(half::f16::from_f32(0.5));
        for j in 0..x[i].scales.len() {
            x[i].scales[j] = (i * 10 + j) as u8;
        }
        for j in 0..x[i].qs.len() {
            x[i].qs[j] = ((i + j) % 256) as u8;
        }

        y[i].d = 1.0;
        for j in 0..y[i].bsums.len() {
            y[i].bsums[j] = ((i + j) * 10) as i16;
        }
        for j in 0..y[i].qs.len() {
            y[i].qs[j] = ((i + j + 1) % 128) as i8; // Fixed: range 0-127 for i8
        }
    }

    // Warmup
    for i in 0..1000 {
        let idx = i % nb; // Access different data each time
        let _ =
            black_box(vec_dot_q4_k_q8_k(&x[idx..idx + 1], &y[idx..idx + 1]));
    }

    // Benchmark - access different blocks each iteration
    let start = Instant::now();
    let mut sum = 0.0f32;
    for i in 0..n_iters {
        let idx = i % nb; // Rotate through blocks
        sum += black_box(vec_dot_q4_k_q8_k(&x[idx..idx + 1], &y[idx..idx + 1]));
    }
    let elapsed = start.elapsed();

    let ns_per_iter = elapsed.as_nanos() as f64 / n_iters as f64;
    let us_per_iter = ns_per_iter / 1000.0;
    println!(
        "Vec dot (Q4_K x Q8_K, nb=1, varied data): {:.2} ns/iter = {:.3} us/iter",
        ns_per_iter, us_per_iter
    );
    println!("Total time: {:?}", elapsed);
    println!("Sum: {}", sum);
}

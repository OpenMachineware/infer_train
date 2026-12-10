// Test vec_dot performance
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::vec_dot::vec_dot_q5_k_q8_k;
#[cfg(target_arch = "aarch64")]
use infer_train::types::{BlockQ5_K, BlockQ8_K, QK_K};

#[cfg(target_arch = "aarch64")]
fn main() {
    let nb = 6; // 1536 / 256 = 6 blocks
    let iterations = 100000;

    println!("=== vec_dot Performance ===");
    println!("Blocks: {}", nb);
    println!("Elements per call: {} * {} = {}", nb, QK_K, nb * QK_K);

    // Create test data
    let x: Vec<BlockQ5_K> = (0..nb)
        .map(|i| BlockQ5_K {
            d: half::f16::from_f32(1.0).to_bits(),
            dmin: half::f16::from_f32(0.0).to_bits(),
            scales: [((i * 7) % 256) as u8; 12],
            qh: [((i * 13) % 256) as u8; 32],
            qs: [((i * 17) % 256) as u8; 128],
        })
        .collect();

    let y: Vec<BlockQ8_K> = (0..nb)
        .map(|i| BlockQ8_K {
            d: 1.0,
            bsums: core::array::from_fn(|j| ((i + j) % 100) as i16),
            qs: core::array::from_fn(|j| ((i * 19 + j * 3) % 256) as i8),
        })
        .collect();

    // Warmup
    for _ in 0..1000 {
        let _ = vec_dot_q5_k_q8_k(&x, &y);
    }

    // Benchmark
    let start = Instant::now();
    let mut result = 0.0f32;
    for _ in 0..iterations {
        result += vec_dot_q5_k_q8_k(&x, &y);
    }
    let elapsed = start.elapsed();
    let ns_per_call = elapsed.as_nanos() as f64 / iterations as f64;
    let flops = 2.0 * (nb * QK_K) as f64;
    let gflops = flops / (ns_per_call / 1e9) / 1e9;

    println!("Time per call: {:.2} ns", ns_per_call);
    println!("GFLOPS: {:.1}", gflops);
    println!("Result: {}", result);
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {}

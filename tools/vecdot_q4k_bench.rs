// Benchmark Q4_K vec_dot for performance comparison with reference implementation

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::vec_dot::vec_dot_q4_k_q8_k_neon;
#[cfg(target_arch = "aarch64")]
use infer_train::types::{BlockQ4_K, BlockQ8_K, QK_K};

#[cfg(target_arch = "aarch64")]
fn main() {
    use std::time::Instant;

    let nb = 6; // 6 * 256 = 1536 elements, same as reference
    let iterations = 100000;

    println!("=== Q4_K vec_dot Benchmark (infer_train) ===");
    println!("Blocks: {}", nb);
    println!("Elements per call: {} * {} = {}", nb, QK_K, nb * QK_K);

    // Create test data with same pattern as reference
    let x: Vec<BlockQ4_K> = (0..nb)
        .map(|i| BlockQ4_K {
            d: half::f16::from_f32(1.0).to_bits(),
            dmin: half::f16::from_f32(0.0).to_bits(),
            scales: core::array::from_fn(|j| ((i * 7 + j * 3) % 64) as u8),
            qs: core::array::from_fn(|j| ((i * 17 + j * 5) % 256) as u8),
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
        let _ = unsafe {
            vec_dot_q4_k_q8_k_neon(
                x.as_ptr() as *const u8,
                y.as_ptr() as *const u8,
                nb,
            )
        };
    }

    // Benchmark
    let start = Instant::now();
    let mut result = 0.0f32;
    for _ in 0..iterations {
        result += unsafe {
            vec_dot_q4_k_q8_k_neon(
                x.as_ptr() as *const u8,
                y.as_ptr() as *const u8,
                nb,
            )
        };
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
fn main() {
    println!("This benchmark requires aarch64 architecture");
}

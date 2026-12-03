// Benchmark vec_dot performance
use infer_train::backend::arm::vec_dot::{vec_dot_q4_k_q8_k, vec_dot_q5_k_q8_k, vec_dot_q6_k_q8_k};
use infer_train::types::{BlockQ4_K, BlockQ5_K, BlockQ6_K, BlockQ8_K, QK_K};
use std::time::Instant;

fn zero_q8k() -> BlockQ8_K {
    BlockQ8_K { d: 1.0, qs: [1i8; 256], bsums: [256i16; 16] }
}

fn main() {
    let nb = 256; // Number of blocks (for 65536 elements)
    let iterations = 10000;

    // Create test data
    let q8_input: Vec<BlockQ8_K> = vec![zero_q8k(); nb];

    // Q4_K test
    let q4_weights: Vec<BlockQ4_K> = vec![
        BlockQ4_K {
            d: half::f16::to_bits(half::f16::from_f32(1.0)),
            dmin: half::f16::to_bits(half::f16::from_f32(0.0)),
            scales: [8; 12],
            qs: [0x88; 128],
        };
        nb
    ];

    // Warmup
    for _ in 0..100 {
        let _ = vec_dot_q4_k_q8_k(&q4_weights, &q8_input);
    }

    // Benchmark Q4_K
    let start = Instant::now();
    for _ in 0..iterations {
        let _ = vec_dot_q4_k_q8_k(&q4_weights, &q8_input);
    }
    let q4_time = start.elapsed().as_nanos() as f64 / iterations as f64;

    // Q5_K test
    let q5_weights: Vec<BlockQ5_K> = vec![
        BlockQ5_K {
            d: half::f16::to_bits(half::f16::from_f32(1.0)),
            dmin: half::f16::to_bits(half::f16::from_f32(0.0)),
            scales: [8; 12],
            qs: [0x88; 128],
            qh: [0; 64],
        };
        nb
    ];

    // Warmup
    for _ in 0..100 {
        let _ = vec_dot_q5_k_q8_k(&q5_weights, &q8_input);
    }

    // Benchmark Q5_K
    let start = Instant::now();
    for _ in 0..iterations {
        let _ = vec_dot_q5_k_q8_k(&q5_weights, &q8_input);
    }
    let q5_time = start.elapsed().as_nanos() as f64 / iterations as f64;

    // Q6_K test
    let q6_weights: Vec<BlockQ6_K> = vec![
        BlockQ6_K {
            ql: [0x88; 128],
            qh: [0; 64],
            scales: [8; 16],
            d: half::f16::to_bits(half::f16::from_f32(1.0)),
        };
        nb
    ];

    // Warmup
    for _ in 0..100 {
        let _ = vec_dot_q6_k_q8_k(&q6_weights, &q8_input);
    }

    // Benchmark Q6_K
    let start = Instant::now();
    for _ in 0..iterations {
        let _ = vec_dot_q6_k_q8_k(&q6_weights, &q8_input);
    }
    let q6_time = start.elapsed().as_nanos() as f64 / iterations as f64;

    println!("vec_dot performance ({} blocks = {} elements):", nb, nb * QK_K);
    println!("  Q4_K: {:.2} ns ({:.1} GFLOPS)", q4_time, (nb * QK_K * 2) as f64 / q4_time);
    println!("  Q5_K: {:.2} ns ({:.1} GFLOPS)", q5_time, (nb * QK_K * 2) as f64 / q5_time);
    println!("  Q6_K: {:.2} ns ({:.1} GFLOPS)", q6_time, (nb * QK_K * 2) as f64 / q6_time);
}

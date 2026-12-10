// Comprehensive vec_dot performance comparison for all formats
// Tests: Q4_K, Q5_K, Q6_K, IQ4_XS, Q4_0, IQ4_NL

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "aarch64")]
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::vec_dot::{
    vec_dot_iq4_nl_q8_0_neon, vec_dot_iq4_xs_q8_k_neon, vec_dot_q4_0_q8_0_neon,
    vec_dot_q4_k_q8_k_neon, vec_dot_q5_k_q8_k_neon, vec_dot_q6_k_q8_k_neon,
};
#[cfg(target_arch = "aarch64")]
use infer_train::types::{
    BlockIQ4NL, BlockIQ4XS, BlockQ4_0, BlockQ4_K, BlockQ5_K, BlockQ6_K,
    BlockQ8_0, BlockQ8_K, QK_K,
};

#[cfg(target_arch = "aarch64")]
fn bench_q4_k(nb: usize, iterations: usize) -> f64 {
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

    let start = Instant::now();
    for _ in 0..iterations {
        let _ = unsafe {
            vec_dot_q4_k_q8_k_neon(
                x.as_ptr() as *const u8,
                y.as_ptr() as *const u8,
                nb,
            )
        };
    }
    let ns_per_call = start.elapsed().as_nanos() as f64 / iterations as f64;
    2.0 * (nb * QK_K) as f64 / (ns_per_call / 1e9) / 1e9
}

#[cfg(target_arch = "aarch64")]
fn bench_q5_k(nb: usize, iterations: usize) -> f64 {
    let x: Vec<BlockQ5_K> = (0..nb)
        .map(|i| BlockQ5_K {
            d: half::f16::from_f32(1.0).to_bits(),
            dmin: half::f16::from_f32(0.0).to_bits(),
            scales: core::array::from_fn(|j| ((i * 7 + j * 3) % 64) as u8),
            qh: core::array::from_fn(|j| ((i * 13 + j) % 256) as u8),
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

    for _ in 0..1000 {
        let _ = unsafe {
            vec_dot_q5_k_q8_k_neon(
                x.as_ptr() as *const u8,
                y.as_ptr() as *const u8,
                nb,
            )
        };
    }

    let start = Instant::now();
    for _ in 0..iterations {
        let _ = unsafe {
            vec_dot_q5_k_q8_k_neon(
                x.as_ptr() as *const u8,
                y.as_ptr() as *const u8,
                nb,
            )
        };
    }
    let ns_per_call = start.elapsed().as_nanos() as f64 / iterations as f64;
    2.0 * (nb * QK_K) as f64 / (ns_per_call / 1e9) / 1e9
}

#[cfg(target_arch = "aarch64")]
fn bench_q6_k(nb: usize, iterations: usize) -> f64 {
    let x: Vec<BlockQ6_K> = (0..nb)
        .map(|i| BlockQ6_K {
            d: half::f16::from_f32(1.0).to_bits(),
            ql: core::array::from_fn(|j| ((i * 17 + j * 5) % 256) as u8),
            qh: core::array::from_fn(|j| ((i * 13 + j) % 256) as u8),
            scales: core::array::from_fn(|j| ((i * 7 + j * 3) % 64) as i8),
        })
        .collect();
    let y: Vec<BlockQ8_K> = (0..nb)
        .map(|i| BlockQ8_K {
            d: 1.0,
            bsums: core::array::from_fn(|j| ((i + j) % 100) as i16),
            qs: core::array::from_fn(|j| ((i * 19 + j * 3) % 256) as i8),
        })
        .collect();

    for _ in 0..1000 {
        let _ = unsafe {
            vec_dot_q6_k_q8_k_neon(
                x.as_ptr() as *const u8,
                y.as_ptr() as *const u8,
                nb,
            )
        };
    }

    let start = Instant::now();
    for _ in 0..iterations {
        let _ = unsafe {
            vec_dot_q6_k_q8_k_neon(
                x.as_ptr() as *const u8,
                y.as_ptr() as *const u8,
                nb,
            )
        };
    }
    let ns_per_call = start.elapsed().as_nanos() as f64 / iterations as f64;
    2.0 * (nb * QK_K) as f64 / (ns_per_call / 1e9) / 1e9
}

#[cfg(target_arch = "aarch64")]
fn bench_iq4_xs(nb: usize, iterations: usize) -> f64 {
    let x: Vec<BlockIQ4XS> = (0..nb)
        .map(|i| BlockIQ4XS {
            d: half::f16::from_f32(1.0).to_bits(),
            scales_h: ((i * 7) % 256) as u16,
            scales_l: core::array::from_fn(|j| ((i * 3 + j) % 256) as u8),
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

    for _ in 0..1000 {
        let _ = unsafe { vec_dot_iq4_xs_q8_k_neon(&x, &y) };
    }

    let start = Instant::now();
    for _ in 0..iterations {
        let _ = unsafe { vec_dot_iq4_xs_q8_k_neon(&x, &y) };
    }
    let ns_per_call = start.elapsed().as_nanos() as f64 / iterations as f64;
    2.0 * (nb * QK_K) as f64 / (ns_per_call / 1e9) / 1e9
}

#[cfg(target_arch = "aarch64")]
fn bench_q4_0(nb: usize, iterations: usize) -> f64 {
    // Q4_0 uses 32-element blocks, Q8_0 also uses 32-element blocks
    let x: Vec<BlockQ4_0> = (0..nb)
        .map(|i| BlockQ4_0 {
            d: half::f16::from_f32(1.0).to_bits(),
            qs: core::array::from_fn(|j| ((i * 17 + j * 5) % 256) as u8),
        })
        .collect();
    let y: Vec<BlockQ8_0> = (0..nb)
        .map(|i| BlockQ8_0 {
            d: half::f16::from_f32(1.0).to_bits(),
            qs: core::array::from_fn(|j| {
                ((i * 19 + j * 3 % 128) as i8 - 64) as i8
            }),
        })
        .collect();

    for _ in 0..1000 {
        let _ = unsafe { vec_dot_q4_0_q8_0_neon(&x, &y) };
    }

    let start = Instant::now();
    for _ in 0..iterations {
        let _ = unsafe { vec_dot_q4_0_q8_0_neon(&x, &y) };
    }
    let ns_per_call = start.elapsed().as_nanos() as f64 / iterations as f64;
    2.0 * (nb * 32) as f64 / (ns_per_call / 1e9) / 1e9
}

#[cfg(target_arch = "aarch64")]
fn bench_iq4_nl(nb: usize, iterations: usize) -> f64 {
    let x: Vec<BlockIQ4NL> = (0..nb)
        .map(|i| BlockIQ4NL {
            d: half::f16::from_f32(1.0).to_bits(),
            qs: core::array::from_fn(|j| ((i * 17 + j * 5) % 256) as u8),
        })
        .collect();
    let y: Vec<BlockQ8_0> = (0..nb)
        .map(|i| BlockQ8_0 {
            d: half::f16::from_f32(1.0).to_bits(),
            qs: core::array::from_fn(|j| {
                ((i * 19 + j * 3 % 128) as i8 - 64) as i8
            }),
        })
        .collect();

    for _ in 0..1000 {
        let _ = unsafe { vec_dot_iq4_nl_q8_0_neon(&x, &y) };
    }

    let start = Instant::now();
    for _ in 0..iterations {
        let _ = unsafe { vec_dot_iq4_nl_q8_0_neon(&x, &y) };
    }
    let ns_per_call = start.elapsed().as_nanos() as f64 / iterations as f64;
    2.0 * (nb * 32) as f64 / (ns_per_call / 1e9) / 1e9
}

#[cfg(target_arch = "aarch64")]
fn main() {
    let nb_k = 6; // 6 * 256 = 1536 elements for K formats
    let nb_0 = 48; // 48 * 32 = 1536 elements for Q4_0/IQ4_NL formats
    let iterations = 100000;

    println!("=== vec_dot Performance Comparison (infer_train) ===");
    println!("Elements per call: 1536");
    println!();

    // Test each format with multiple runs
    println!("Q4_K:");
    for _ in 0..3 {
        println!("  {:.1} GFLOPS", bench_q4_k(nb_k, iterations));
    }

    println!("Q5_K:");
    for _ in 0..3 {
        println!("  {:.1} GFLOPS", bench_q5_k(nb_k, iterations));
    }

    println!("Q6_K:");
    for _ in 0..3 {
        println!("  {:.1} GFLOPS", bench_q6_k(nb_k, iterations));
    }

    println!("IQ4_XS:");
    for _ in 0..3 {
        println!("  {:.1} GFLOPS", bench_iq4_xs(nb_k, iterations));
    }

    println!("Q4_0:");
    for _ in 0..3 {
        println!("  {:.1} GFLOPS", bench_q4_0(nb_0, iterations));
    }

    println!("IQ4_NL:");
    for _ in 0..3 {
        println!("  {:.1} GFLOPS", bench_iq4_nl(nb_0, iterations));
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark requires aarch64 architecture");
}

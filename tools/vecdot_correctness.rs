// Verify Q4_K vec_dot correctness by comparing results

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::vec_dot::vec_dot_q4_k_q8_k_neon;
#[cfg(target_arch = "aarch64")]
use infer_train::types::{BlockQ4_K, BlockQ8_K, QK_K};

#[cfg(target_arch = "aarch64")]
fn main() {
    println!("=== Q4_K vec_dot Correctness Test ===");

    // Test with multiple block counts
    for nb in [1, 2, 4, 6, 8] {
        // Create test data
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

        let result = unsafe {
            vec_dot_q4_k_q8_k_neon(
                x.as_ptr() as *const u8,
                y.as_ptr() as *const u8,
                nb,
            )
        };
        println!("nb={}, result={:.6}", nb, result);
    }

    // Print first block's raw data for cross-check
    println!("\n=== First block raw data ===");
    let x0 = BlockQ4_K {
        d: half::f16::from_f32(1.0).to_bits(),
        dmin: half::f16::from_f32(0.0).to_bits(),
        scales: core::array::from_fn(|j| (j * 3 % 64) as u8),
        qs: core::array::from_fn(|j| (j * 5 % 256) as u8),
    };
    let y0 = BlockQ8_K {
        d: 1.0,
        bsums: core::array::from_fn(|j| (j % 100) as i16),
        qs: core::array::from_fn(|j| (j * 3 % 256) as i8),
    };

    println!("x.scales[:12]: {:?}", &x0.scales);
    println!("y.bsums[:16]: {:?}", &y0.bsums);
    println!("y.qs[:16]: {:?}", &y0.qs[..16]);
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark requires aarch64 architecture");
}

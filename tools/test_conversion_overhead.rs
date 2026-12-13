//! Test F16→F32 conversion + allocation overhead
use std::time::Instant;

fn main() {
    // Qwen-1.5B dimensions
    let n_kv_heads = 2;
    let head_dim = 128;
    let kv_len = 512; // Typical prefill length

    // Total size per layer
    let kv_size = 2 * n_kv_heads * kv_len * head_dim; // K + V

    println!("=== F16→F32 Conversion Overhead Test ===");
    println!(
        "KV size per layer: {} F16 elements = {} bytes",
        kv_size,
        kv_size * 2
    );
    println!("F32 size per layer: {} bytes", kv_size * 4);

    // Create test data
    let k_f16: Vec<half::f16> = vec![half::f16::from_f32(0.5); kv_size];
    let v_f16: Vec<half::f16> = vec![half::f16::from_f32(0.5); kv_size];

    // Warmup
    for _ in 0..5 {
        let k_f32: Vec<f32> = k_f16.iter().map(|f| f.to_f32()).collect();
        let v_f32: Vec<f32> = v_f16.iter().map(|f| f.to_f32()).collect();
        std::hint::black_box((k_f32, v_f32));
    }

    // Test 1: Conversion + allocation
    let iterations = 100;
    let start = Instant::now();
    for _ in 0..iterations {
        let k_f32: Vec<f32> = k_f16.iter().map(|f| f.to_f32()).collect();
        let v_f32: Vec<f32> = v_f16.iter().map(|f| f.to_f32()).collect();
        std::hint::black_box((k_f32, v_f32));
    }
    let conv_alloc_time =
        start.elapsed().as_micros() as f64 / iterations as f64;

    // Test 2: Pre-allocated buffer conversion (no allocation)
    let mut k_f32_buf: Vec<f32> = vec![0.0; kv_size];
    let mut v_f32_buf: Vec<f32> = vec![0.0; kv_size];

    let start = Instant::now();
    for _ in 0..iterations {
        for (i, &f) in k_f16.iter().enumerate() {
            k_f32_buf[i] = f.to_f32();
        }
        for (i, &f) in v_f16.iter().enumerate() {
            v_f32_buf[i] = f.to_f32();
        }
        std::hint::black_box((&k_f32_buf, &v_f32_buf));
    }
    let conv_no_alloc_time =
        start.elapsed().as_micros() as f64 / iterations as f64;

    // Test 3: Just allocation (no conversion)
    let start = Instant::now();
    for _ in 0..iterations {
        let k_f32: Vec<f32> = vec![0.0; kv_size];
        let v_f32: Vec<f32> = vec![0.0; kv_size];
        std::hint::black_box((k_f32, v_f32));
    }
    let alloc_only_time =
        start.elapsed().as_micros() as f64 / iterations as f64;

    // Test 4: Using existing fcvtl-based conversion (from repack.rs)
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let start = Instant::now();
        for _ in 0..iterations {
            unsafe {
                // Process 8 F16 values at a time using fcvtl
                for i in (0..kv_size).step_by(8) {
                    // Load 8 F16 values as 128-bit vector
                    let f16_ptr = k_f16.as_ptr().add(i) as *const u16;
                    let f16_vec = vld1q_u16(f16_ptr);

                    // Convert lower 4 and upper 4 separately
                    let f32_low =
                        vcvtq_f32_u32(vmovl_u16(vget_low_u16(f16_vec)));
                    let f32_high =
                        vcvtq_f32_u32(vmovl_u16(vget_high_u16(f16_vec)));

                    vst1q_f32(k_f32_buf.as_mut_ptr().add(i), f32_low);
                    vst1q_f32(k_f32_buf.as_mut_ptr().add(i + 4), f32_high);
                }
                for i in (0..kv_size).step_by(8) {
                    let f16_ptr = v_f16.as_ptr().add(i) as *const u16;
                    let f16_vec = vld1q_u16(f16_ptr);
                    let f32_low =
                        vcvtq_f32_u32(vmovl_u16(vget_low_u16(f16_vec)));
                    let f32_high =
                        vcvtq_f32_u32(vmovl_u16(vget_high_u16(f16_vec)));
                    vst1q_f32(v_f32_buf.as_mut_ptr().add(i), f32_low);
                    vst1q_f32(v_f32_buf.as_mut_ptr().add(i + 4), f32_high);
                }
            }
            std::hint::black_box((&k_f32_buf, &v_f32_buf));
        }
        let neon_conv_time =
            start.elapsed().as_micros() as f64 / iterations as f64;

        // Note: This converts u16 bits to f32, but half::f16 is not raw u16 bits
        // We need to reinterpret, but for timing comparison this shows NEON speed
        println!("\n--- NEON vectorized (reinterpret as u16) ---");
        println!("NEON conversion: {:.2} µs", neon_conv_time);
        println!(
            "NEON total (28 layers): {:.2} ms",
            neon_conv_time * 28.0 / 1000.0
        );
    }

    println!("\n--- Results per layer ---");
    println!("Conversion + allocation: {:.2} µs", conv_alloc_time);
    println!("Conversion (pre-allocated): {:.2} µs", conv_no_alloc_time);
    println!("Allocation only: {:.2} µs", alloc_only_time);

    println!("\n--- For 28 layers ---");
    println!(
        "Total conversion + alloc: {:.2} ms",
        conv_alloc_time * 28.0 / 1000.0
    );
    println!(
        "Total conv (pre-allocated): {:.2} ms",
        conv_no_alloc_time * 28.0 / 1000.0
    );
}

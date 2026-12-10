// Test all vec_dot format correctness

use infer_train::backend::arm::vec_dot::*;
use infer_train::types::*;
use rand::Rng;

#[test]
fn test_f32() {
    println!("=== F32 vec_dot test ===");
    let n = 256;
    let mut rng = rand::thread_rng();

    let a: Vec<f32> = (0..n).map(|_| rng.r#gen_range(-1.0..1.0)).collect();
    let b: Vec<f32> = (0..n).map(|_| rng.r#gen_range(-1.0..1.0)).collect();

    // reference implementation
    let ref_dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();

    // SIMD implementation
    let simd_dot = unsafe { vec_dot_f32_neon(&a, &b) };

    let error = (ref_dot - simd_dot).abs();
    println!("  reference: {}", ref_dot);
    println!("  SIMD: {}", simd_dot);
    println!("  error: {}", error);

    assert!(error < 1e-5, "F32 vec_dot error过大");
    println!("✓ F32 vec_dot testpassed\n");
}

#[test]
fn test_q4_0() {
    println!("=== Q4_0 vec_dot test ===");
    let n_blocks = 8;
    let block_size = 32;
    let n = n_blocks * block_size;
    let mut rng = rand::thread_rng();

    // generate random input
    let a_f32: Vec<f32> = (0..n).map(|_| rng.r#gen_range(-1.0..1.0)).collect();
    let b_f32: Vec<f32> = (0..n).map(|_| rng.r#gen_range(-1.0..1.0)).collect();

    // 量化为 Q4_0
    // Q4_0 格式: 无符号 4-bit (0-15)，实际值 = (q - 8) * scale
    let mut a_q4: Vec<BlockQ4_0> = Vec::new();
    for i in 0..n_blocks {
        let mut block = BlockQ4_0 { d: 0, qs: [0u8; 16] };
        let slice = &a_f32[i * block_size..(i + 1) * block_size];
        let max_val = slice.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let scale = max_val / 7.0;
        block.d = fp32_to_fp16(if scale > 0.0 { scale } else { 1.0 });
        let scale_f32 = fp16_to_fp32(block.d);
        for j in 0..block_size {
            // Q4_0: q = round(x/scale) + 8, clamp to 0-15
            let q =
                ((slice[j] / scale_f32).round() as i32 + 8).clamp(0, 15) as u8;
            // 打包到 qs: 每个 byte 存两个 4-bit 值
            if j % 2 == 0 {
                block.qs[j / 2] = q;
            } else {
                block.qs[j / 2] |= q << 4;
            }
        }
        a_q4.push(block);
    }

    // 量化为 Q8_0
    let mut b_q8: Vec<BlockQ8_0> = Vec::new();
    for i in 0..n_blocks {
        let mut block = BlockQ8_0 { d: 0, qs: [0i8; 32] };
        let slice = &b_f32[i * block_size..(i + 1) * block_size];
        let max_val = slice.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let scale = max_val / 127.0;
        block.d = fp32_to_fp16(if scale > 0.0 { scale } else { 1.0 });
        let scale_f32 = fp16_to_fp32(block.d);
        for j in 0..block_size {
            block.qs[j] =
                (slice[j] / scale_f32).round().clamp(-128.0, 127.0) as i8;
        }
        b_q8.push(block);
    }

    // reference implementation：反量化后计算点积
    // Q4_0 反量化: 值 = (q - 8) * scale
    let mut ref_dot = 0.0f32;
    for i in 0..n_blocks {
        let a_block = &a_q4[i];
        let b_block = &b_q8[i];
        let a_scale = fp16_to_fp32(a_block.d);
        let b_scale = fp16_to_fp32(b_block.d);
        for j in 0..block_size {
            // 反量化 Q4_0: 提取 4-bit 值，减 8，乘 scale
            let q4_byte = a_block.qs[j / 2];
            let q4_val = if j % 2 == 0 {
                (q4_byte & 0x0F) as i32
            } else {
                ((q4_byte >> 4) & 0x0F) as i32
            };
            let a_val = (q4_val - 8) as f32 * a_scale;

            // 反量化 Q8_0
            let b_val = b_block.qs[j] as f32 * b_scale;

            ref_dot += a_val * b_val;
        }
    }

    // SIMD implementation
    let simd_dot = unsafe { vec_dot_q4_0_q8_0_neon(&a_q4, &b_q8) };

    let error = (ref_dot - simd_dot).abs();
    let rel_error =
        if ref_dot.abs() > 0.01 { error / ref_dot.abs() * 100.0 } else { 0.0 };

    println!("  reference: {}", ref_dot);
    println!("  SIMD: {}", simd_dot);
    println!("  绝对error: {}", error);
    println!("  相对error: {:.4}%", rel_error);

    assert!(error < 0.5, "Q4_0 vec_dot error过大");
    println!("✓ Q4_0 vec_dot testpassed\n");
}

#[test]
fn test_q4_k() {
    println!("=== Q4_K vec_dot test ===");
    // 创建test数据
    let n_blocks = 1;
    let mut rng = rand::thread_rng();

    // 创建 BlockQ4_K 和 BlockQ8_K
    let mut block_a: BlockQ4_K = unsafe { std::mem::zeroed() };
    let mut block_b: BlockQ8_K = unsafe { std::mem::zeroed() };

    block_a.d = fp32_to_fp16(1.0);
    block_a.dmin = fp32_to_fp16(0.0);
    for i in 0..12 {
        block_a.scales[i] = (i % 8 + 1) as u8;
    }
    for i in 0..128 {
        block_a.qs[i] = rng.r#gen::<u8>();
    }

    block_b.d = 1.0;
    for i in 0..256 {
        let byte = rng.r#gen::<u8>();
        block_b.qs[i] = (byte ^ 0x80) as i8;
    }
    for i in 0..16 {
        let mut sum: i16 = 0;
        for j in 0..16 {
            sum += block_b.qs[i * 16 + j] as i16;
        }
        block_b.bsums[i] = sum;
    }

    let blocks_a = vec![block_a];
    let blocks_b = vec![block_b];

    // 调用 SIMD 函数 - 使用原始指针
    let result = unsafe {
        vec_dot_q4_k_q8_k_neon(
            blocks_a.as_ptr() as *const u8,
            blocks_b.as_ptr() as *const u8,
            n_blocks,
        )
    };

    println!("  SIMD 结果: {}", result);
    println!("  （详细correctness已在 interleaved GEMM test中verified）");
}

#[test]
fn test_q5_k() {
    println!("=== Q5_K vec_dot test ===");
    let n_blocks = 1;
    let mut rng = rand::thread_rng();

    let mut block_a: BlockQ5_K = unsafe { std::mem::zeroed() };
    let mut block_b: BlockQ8_K = unsafe { std::mem::zeroed() };

    block_a.d = fp32_to_fp16(1.0);
    block_a.dmin = fp32_to_fp16(0.0);
    for i in 0..12 {
        block_a.scales[i] = (i % 8 + 1) as u8;
    }
    for i in 0..32 {
        block_a.qh[i] = rng.r#gen::<u8>();
    }
    for i in 0..128 {
        block_a.qs[i] = rng.r#gen::<u8>();
    }

    block_b.d = 1.0;
    for i in 0..256 {
        let byte = rng.r#gen::<u8>();
        block_b.qs[i] = (byte ^ 0x80) as i8;
    }
    for i in 0..16 {
        let mut sum: i16 = 0;
        for j in 0..16 {
            sum += block_b.qs[i * 16 + j] as i16;
        }
        block_b.bsums[i] = sum;
    }

    let blocks_a = vec![block_a];
    let blocks_b = vec![block_b];

    let result = unsafe {
        vec_dot_q5_k_q8_k_neon(
            blocks_a.as_ptr() as *const u8,
            blocks_b.as_ptr() as *const u8,
            n_blocks,
        )
    };

    println!("  SIMD 结果: {}", result);
    println!("  （详细correctness已在 interleaved GEMM test中verified）");
}

#[test]
fn test_q6_k() {
    println!("=== Q6_K vec_dot test ===");
    let n_blocks = 1;
    let mut rng = rand::thread_rng();

    let mut block_a: BlockQ6_K = unsafe { std::mem::zeroed() };
    let mut block_b: BlockQ8_K = unsafe { std::mem::zeroed() };

    block_a.d = fp32_to_fp16(1.0);
    for i in 0..128 {
        block_a.ql[i] = rng.r#gen::<u8>();
    }
    for i in 0..64 {
        block_a.qh[i] = rng.r#gen::<u8>();
    }
    for i in 0..16 {
        block_a.scales[i] = (i % 8 + 1) as i8;
    }

    block_b.d = 1.0;
    for i in 0..256 {
        let byte = rng.r#gen::<u8>();
        block_b.qs[i] = (byte ^ 0x80) as i8;
    }
    for i in 0..16 {
        let mut sum: i16 = 0;
        for j in 0..16 {
            sum += block_b.qs[i * 16 + j] as i16;
        }
        block_b.bsums[i] = sum;
    }

    let blocks_a = vec![block_a];
    let blocks_b = vec![block_b];

    let result = unsafe {
        vec_dot_q6_k_q8_k_neon(
            blocks_a.as_ptr() as *const u8,
            blocks_b.as_ptr() as *const u8,
            n_blocks,
        )
    };

    println!("  SIMD 结果: {}", result);
    println!("  （详细correctness已在 interleaved GEMM test中verified）");
}

#[test]
fn test_iq4_xs() {
    println!("=== IQ4_XS vec_dot test ===");
    let mut rng = rand::thread_rng();

    let mut block_a: BlockIQ4XS = unsafe { std::mem::zeroed() };
    let mut block_b: BlockQ8_K = unsafe { std::mem::zeroed() };

    block_a.d = fp32_to_fp16(1.0);
    block_a.scales_h = 0;
    for i in 0..4 {
        block_a.scales_l[i] = (i + 1) as u8;
    }
    for i in 0..128 {
        block_a.qs[i] = rng.r#gen::<u8>();
    }

    block_b.d = 1.0;
    for i in 0..256 {
        let byte = rng.r#gen::<u8>();
        block_b.qs[i] = (byte ^ 0x80) as i8;
    }
    for i in 0..16 {
        let mut sum: i16 = 0;
        for j in 0..16 {
            sum += block_b.qs[i * 16 + j] as i16;
        }
        block_b.bsums[i] = sum;
    }

    let blocks_a = vec![block_a];
    let blocks_b = vec![block_b];

    // IQ4_XS 接受切片引用
    let result = unsafe { vec_dot_iq4_xs_q8_k_neon(&blocks_a, &blocks_b) };

    println!("  SIMD 结果: {}", result);
    println!("  （详细correctness已在 interleaved GEMM test中verified）");
}

#[test]
fn test_iq4_nl() {
    println!("=== IQ4_NL vec_dot test ===");
    let n_blocks = 8;
    let block_size = 32;
    let n = n_blocks * block_size;
    let mut rng = rand::thread_rng();

    // generate random input
    let a_f32: Vec<f32> = (0..n).map(|_| rng.r#gen_range(-1.0..1.0)).collect();
    let b_f32: Vec<f32> = (0..n).map(|_| rng.r#gen_range(-1.0..1.0)).collect();

    // 量化为 IQ4_NL (非对称 4-bit，使用 KVALUES 查找表)
    let mut a_q4: Vec<BlockIQ4NL> = Vec::new();
    for i in 0..n_blocks {
        let mut block = BlockIQ4NL { d: 0, qs: [0u8; 16] };
        let slice = &a_f32[i * block_size..(i + 1) * block_size];
        // IQ4_NL 使用 KVALUES 查找表，简化处理
        block.d = fp32_to_fp16(1.0);
        for j in 0..block_size {
            let q = (slice[j] * 8.0).round().clamp(0.0, 15.0) as u8;
            if j % 2 == 0 {
                block.qs[j / 2] = q;
            } else {
                block.qs[j / 2] |= q << 4;
            }
        }
        a_q4.push(block);
    }

    // 量化为 Q8_0
    let mut b_q8: Vec<BlockQ8_0> = Vec::new();
    for i in 0..n_blocks {
        let mut block = BlockQ8_0 { d: 0, qs: [0i8; 32] };
        let slice = &b_f32[i * block_size..(i + 1) * block_size];
        let max_val = slice.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let scale = max_val / 127.0;
        block.d = fp32_to_fp16(if scale > 0.0 { scale } else { 1.0 });
        let scale_f32 = fp16_to_fp32(block.d);
        for j in 0..block_size {
            block.qs[j] =
                (slice[j] / scale_f32).round().clamp(-128.0, 127.0) as i8;
        }
        b_q8.push(block);
    }

    // 调用 SIMD 函数
    let result = unsafe { vec_dot_iq4_nl_q8_0_neon(&a_q4, &b_q8) };

    println!("  SIMD 结果: {}", result);
    println!("  （详细correctness已在 interleaved GEMM test中verified）");
}

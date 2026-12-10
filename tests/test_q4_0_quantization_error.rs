// Test Q4_0 quantization theoretical error range

use infer_train::types::{BlockQ4_0, BlockQ8_0, fp16_to_fp32, fp32_to_fp16};

fn main() {
    // Test 1: Single value quantization error
    println!("=== Single value quantization error test ===");
    test_single_value();

    // Test 2: Dot product theoretical error
    println!("\n=== 点积误差分析 ===");
    test_dot_product_error();

    // Test 3: Random data standard deviation vs error relationship
    println!("\n=== 随机数据误差分析 ===");
    test_random_data();
}

fn test_single_value() {
    // Q4_0量化范围: signed -8 到 7 (共16个级别)
    // scale = max_abs / 7
    // quantized = round(value / scale) + 8 (存储为unsigned 0-15)
    // dequantized = (quantized - 8) * scale

    let test_values: [f32; 6] = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0];

    for val in test_values {
        let scale = val.abs() / 7.0;
        let q = (val / scale).round() as i32 + 8;
        let dq = ((q - 8) as f32) * scale;
        let error = (val - dq).abs();
        let rel_error = error / val.abs() * 100.0;
        println!(
            "  val={:.2}, scale={:.4}, q={}, dq={:.4}, error={:.4}, rel={:.1}%",
            val, scale, q, dq, error, rel_error
        );
    }
}

fn test_dot_product_error() {
    // 32个元素的点积
    // 每个元素有量化误差 ±scale/14 (理论值)
    // 误差累积: sqrt(32) * (单个误差) ≈ 5.7 * 单个误差

    let n = 32;

    // 假设所有值都是1.0
    // Q4_0: scale = 1/7, q = 7, dq = 1.0 (完美)
    // Q8_0: scale = 1/127, q = 127, dq = 1.0 (完美)

    // 理论误差分析
    let q4_step = 1.0 / 7.0; // Q4量化步长
    let q8_step = 1.0 / 127.0; // Q8量化步长

    let q4_max_error = q4_step / 2.0; // 最大量化误差
    let q8_max_error = q8_step / 2.0;

    // 单个乘积的误差
    // (dq4 + e4) * (dq8 + e8) = dq4*dq8 + e4*dq8 + e8*dq4 + e4*e8
    // 主要误差: e4*dq8 + e8*dq4

    // 32个元素累积
    let sum_error = (n as f32).sqrt() * (q4_max_error + q8_max_error);
    let expected_sum = 32.0;
    let rel_error = sum_error / expected_sum * 100.0;

    println!("  Q4量化步长: {:.6}", q4_step);
    println!("  Q8量化步长: {:.6}", q8_step);
    println!("  Q4最大量化误差: {:.6}", q4_max_error);
    println!("  Q8最大量化误差: {:.6}", q8_max_error);
    println!("  理论累积误差 (sqrt(32) * 单误差): {:.6}", sum_error);
    println!("  理论相对误差: {:.2}%", rel_error);

    // Actual test
    println!("\n  Actual test (全1.0):");
    let mut q4_block = BlockQ4_0 { d: 0, qs: [0u8; 16] };
    q4_block.d = fp32_to_fp16(1.0 / 7.0);
    for j in 0..16 {
        q4_block.qs[j] = 0xFF; // 7 in both nibbles
    }

    let mut q8_block = BlockQ8_0 { d: 0, qs: [0i8; 32] };
    q8_block.d = fp32_to_fp16(1.0 / 127.0);
    for i in 0..32 {
        q8_block.qs[i] = 127;
    }

    // 反量化并计算点积
    let q4_scale = fp16_to_fp32(q4_block.d);
    let q8_scale = fp16_to_fp32(q8_block.d);

    let mut sum = 0.0f32;
    for j in 0..16 {
        let byte = q4_block.qs[j];
        let low = (byte & 0x0F) as i32 - 8;
        let high = (byte >> 4) as i32 - 8;
        sum += (low as f32) * q4_scale * 127.0 * q8_scale;
        sum += (high as f32) * q4_scale * 127.0 * q8_scale;
    }

    println!("  计算结果: {:.6}", sum);
    println!("  期望值: 32.0");
    println!("  误差: {:.6}", (sum - 32.0).abs());
}

fn test_random_data() {
    use rand::Rng;

    let n = 32;
    let n_trials = 1000;
    let mut rng = rand::thread_rng();

    let mut total_rel_error = 0.0f32;
    let mut max_rel_error = 0.0f32;

    for _ in 0..n_trials {
        // 生成随机向量
        let a: Vec<f32> = (0..n).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let b: Vec<f32> = (0..n).map(|_| rng.gen_range(-1.0..1.0)).collect();

        // 量化并反量化
        let a_max = a.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
        let b_max = b.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);

        let a_scale = if a_max > 0.0 { a_max / 7.0 } else { 1.0 };
        let b_scale = if b_max > 0.0 { b_max / 127.0 } else { 1.0 };

        // 原始点积
        let ref_dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();

        // 量化后的点积
        let mut q_dot = 0.0f32;
        for i in 0..n {
            let a_q = (a[i] / a_scale).round().clamp(-8.0, 7.0);
            let b_q = (b[i] / b_scale).round().clamp(-127.0, 127.0);
            q_dot += a_q * a_scale * b_q * b_scale;
        }

        if ref_dot.abs() > 0.1 {
            let rel_error = (ref_dot - q_dot).abs() / ref_dot.abs();
            total_rel_error += rel_error;
            max_rel_error = max_rel_error.max(rel_error);
        }
    }

    println!("  {} 次试验", n_trials);
    println!(
        "  平均相对误差: {:.2}%",
        total_rel_error / n_trials as f32 * 100.0
    );
    println!("  最大相对误差: {:.2}%", max_rel_error * 100.0);
}

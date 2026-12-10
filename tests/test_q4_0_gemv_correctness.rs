// Correct quantization error test

use rand::Rng;

fn main() {
    println!("=== Correct quantization precision test ===\n");

    // Test 1: Use larger value range to ensure dot product is not too small
    test_large_values();

    // Test 2: Use matrix multiplication with larger output scale
    test_matrix_product();

    // Test 3: Only count dot products above threshold
    test_filtered_dot();
}

fn test_large_values() {
    println!("Test 1: Large value range (avoid small dot products)");
    let mut rng = rand::thread_rng();
    let n = 32;
    let n_trials = 1000;

    let mut total_abs_error = 0.0f32;
    let mut total_ref = 0.0f32;
    let mut max_rel_error = 0.0f32;

    for _ in 0..n_trials {
        // 使用较大的值范围
        let a: Vec<f32> = (0..n).map(|_| rng.gen_range(-10.0..10.0)).collect();
        let b: Vec<f32> = (0..n).map(|_| rng.gen_range(-10.0..10.0)).collect();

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

        let abs_error = (ref_dot - q_dot).abs();
        total_abs_error += abs_error;
        total_ref += ref_dot.abs();

        if ref_dot.abs() > 1.0 {
            let rel_error = abs_error / ref_dot.abs();
            max_rel_error = max_rel_error.max(rel_error);
        }
    }

    println!("  平均绝对误差: {:.4}", total_abs_error / n_trials as f32);
    println!("  平均点积幅度: {:.4}", total_ref / n_trials as f32);
    println!("  平均相对误差 (过滤<1): {:.2}%", max_rel_error * 100.0);
}

fn test_matrix_product() {
    println!("\nTest 2: Matrix multiplication (larger output, averaged error)");
    let mut rng = rand::thread_rng();
    let n = 256; // K dimension
    let nc = 32; // output columns
    let n_trials = 100;

    let mut total_rmse = 0.0f32;
    let mut max_rel_error = 0.0f32;

    for _ in 0..n_trials {
        // 生成矩阵
        let a: Vec<f32> =
            (0..nc * n).map(|_| rng.gen_range(-2.0..2.0)).collect();
        let b: Vec<f32> = (0..n).map(|_| rng.gen_range(-2.0..2.0)).collect();

        // 原始矩阵乘法
        let mut ref_out: Vec<f32> = vec![0.0; nc];
        for col in 0..nc {
            for k in 0..n {
                ref_out[col] += a[col * n + k] * b[k];
            }
        }

        // 量化并反量化
        let mut q_out: Vec<f32> = vec![0.0; nc];
        for col in 0..nc {
            let a_slice = &a[col * n..(col + 1) * n];
            let a_max = a_slice.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
            let a_scale = if a_max > 0.0 { a_max / 7.0 } else { 1.0 };

            let b_max = b.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
            let b_scale = if b_max > 0.0 { b_max / 127.0 } else { 1.0 };

            let mut sum = 0.0f32;
            for i in 0..n {
                let a_q = (a_slice[i] / a_scale).round().clamp(-8.0, 7.0);
                let b_q = (b[i] / b_scale).round().clamp(-127.0, 127.0);
                sum += a_q * a_scale * b_q * b_scale;
            }
            q_out[col] = sum;
        }

        // 计算RMSE
        let mut squared_error = 0.0f32;
        let mut valid_count = 0;
        for col in 0..nc {
            let error = ref_out[col] - q_out[col];
            squared_error += error * error;
            if ref_out[col].abs() > 1.0 {
                let rel = error.abs() / ref_out[col].abs();
                max_rel_error = max_rel_error.max(rel);
                valid_count += 1;
            }
        }
        total_rmse += (squared_error / nc as f32).sqrt();
    }

    println!("  平均RMSE: {:.4}", total_rmse / n_trials as f32);
    println!("  最大相对误差 (过滤<1): {:.2}%", max_rel_error * 100.0);
}

fn test_filtered_dot() {
    println!("\nTest 3: Only count|点积|>10的case");
    let mut rng = rand::thread_rng();
    let n = 32;
    let n_trials = 10000;
    let threshold = 10.0f32;

    let mut total_rel_error = 0.0f32;
    let mut valid_count = 0;
    let mut max_rel_error = 0.0f32;

    for _ in 0..n_trials {
        let a: Vec<f32> = (0..n).map(|_| rng.gen_range(-5.0..5.0)).collect();
        let b: Vec<f32> = (0..n).map(|_| rng.gen_range(-5.0..5.0)).collect();

        let a_max = a.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
        let b_max = b.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);

        let a_scale = if a_max > 0.0 { a_max / 7.0 } else { 1.0 };
        let b_scale = if b_max > 0.0 { b_max / 127.0 } else { 1.0 };

        let ref_dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();

        let mut q_dot = 0.0f32;
        for i in 0..n {
            let a_q = (a[i] / a_scale).round().clamp(-8.0, 7.0);
            let b_q = (b[i] / b_scale).round().clamp(-127.0, 127.0);
            q_dot += a_q * a_scale * b_q * b_scale;
        }

        if ref_dot.abs() > threshold {
            let rel_error = (ref_dot - q_dot).abs() / ref_dot.abs();
            total_rel_error += rel_error;
            max_rel_error = max_rel_error.max(rel_error);
            valid_count += 1;
        }
    }

    println!("  总试验: {}", n_trials);
    println!("  有效试验 (|点积|>10): {}", valid_count);
    println!(
        "  平均相对误差: {:.2}%",
        total_rel_error / valid_count as f32 * 100.0
    );
    println!("  最大相对误差: {:.2}%", max_rel_error * 100.0);
}

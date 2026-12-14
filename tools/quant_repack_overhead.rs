//! Measure quantization and repack overhead
use std::time::Instant;

fn main() {
    // Typical dimensions for Qwen-1.5B
    let hidden_size = 1536;
    let intermediate_size = 8960;
    let n_tokens = 512;

    println!("=== Quantization and Repack Overhead ===");
    println!(
        "hidden_size: {}, intermediate_size: {}, n_tokens: {}",
        hidden_size, intermediate_size, n_tokens
    );

    // Create test input
    let input_gate: Vec<f32> =
        (0..n_tokens * hidden_size).map(|i| (i as f32 * 0.001) % 1.0).collect();
    let input_down: Vec<f32> = (0..n_tokens * intermediate_size)
        .map(|i| (i as f32 * 0.001) % 1.0)
        .collect();

    // Measure gate/up quantization (F32 -> Q8_K)
    let iterations = 100;
    let mut times = Vec::new();
    for _ in 0..iterations {
        let mut quant_buf = infer_train::inference::QuantizedInputBatch::new();
        let start = Instant::now();
        infer_train::inference::quantize_input_batch(
            &input_gate,
            hidden_size,
            n_tokens,
            infer_train::types::QuantType::Q5_K,
            &mut quant_buf,
        )
        .unwrap();
        times.push(start.elapsed().as_micros() as f64);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let quant_time_gate = times[iterations / 2];

    // Measure down quantization
    times.clear();
    for _ in 0..iterations {
        let mut quant_buf = infer_train::inference::QuantizedInputBatch::new();
        let start = Instant::now();
        infer_train::inference::quantize_input_batch(
            &input_down,
            intermediate_size,
            n_tokens,
            infer_train::types::QuantType::Q5_K,
            &mut quant_buf,
        )
        .unwrap();
        times.push(start.elapsed().as_micros() as f64);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let quant_time_down = times[iterations / 2];

    println!("\nQuantization (F32 -> Q8_K):");
    println!("  gate/up ({} features): {:.2} µs", hidden_size, quant_time_gate);
    println!(
        "  down ({} features): {:.2} µs",
        intermediate_size, quant_time_down
    );

    // Now measure repack overhead
    let mut quant_buf = infer_train::inference::QuantizedInputBatch::new();
    infer_train::inference::quantize_input_batch(
        &input_gate,
        hidden_size,
        n_tokens,
        infer_train::types::QuantType::Q5_K,
        &mut quant_buf,
    )
    .unwrap();
    let q8_k_input = &quant_buf.q8_k;

    times.clear();
    for _ in 0..iterations {
        let start = Instant::now();
        let _ = infer_train::backend::arm::repack::repack_input_q8_k(
            q8_k_input,
            n_tokens,
            hidden_size,
        );
        times.push(start.elapsed().as_micros() as f64);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let repack_time_gate = times[iterations / 2];

    // Measure down repack
    let mut quant_buf = infer_train::inference::QuantizedInputBatch::new();
    infer_train::inference::quantize_input_batch(
        &input_down,
        intermediate_size,
        n_tokens,
        infer_train::types::QuantType::Q5_K,
        &mut quant_buf,
    )
    .unwrap();
    let q8_k_input = &quant_buf.q8_k;

    times.clear();
    for _ in 0..iterations {
        let start = Instant::now();
        let _ = infer_train::backend::arm::repack::repack_input_q8_k(
            q8_k_input,
            n_tokens,
            intermediate_size,
        );
        times.push(start.elapsed().as_micros() as f64);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let repack_time_down = times[iterations / 2];

    println!("\nRepack (Q8_K -> Q8_Kx4):");
    println!(
        "  gate/up ({} features): {:.2} µs",
        hidden_size, repack_time_gate
    );
    println!(
        "  down ({} features): {:.2} µs",
        intermediate_size, repack_time_down
    );

    println!("\nTotal overhead per layer:");
    println!("  Quantization: {:.2} µs", quant_time_gate + quant_time_down);
    println!("  Repack: {:.2} µs", repack_time_gate + repack_time_down);
    println!(
        "  Combined: {:.2} µs",
        quant_time_gate + quant_time_down + repack_time_gate + repack_time_down
    );

    println!("\nTotal overhead 28 layers:");
    let total = (quant_time_gate
        + quant_time_down
        + repack_time_gate
        + repack_time_down)
        * 28.0
        / 1000.0;
    println!("  Combined: {:.2} ms", total);
}

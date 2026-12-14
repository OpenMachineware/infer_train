//! Detailed prefill breakdown analysis
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: {} <model.gguf>", args[0]);
        std::process::exit(1);
    }
    let model_path = &args[1];

    // Load model
    let gguf = infer_train::model::GGUFFile::load(model_path).unwrap();
    let tokenizer = infer_train::tokenizer::create_tokenizer(
        gguf.tokenizer_metadata().unwrap(),
    )
    .unwrap();
    let model =
        infer_train::inference::SimpleModel::load(model_path, tokenizer)
            .unwrap();
    let config = model.config().clone();
    let mut executor = infer_train::inference::ForwardExecutor::new(model);

    let hidden_size = config.hidden_size;
    let intermediate_size = config.intermediate_size;
    let n_tokens = 512;

    println!("=== Detailed Prefill Breakdown ===");
    println!("Model: {}", model_path);
    println!(
        "hidden_size: {}, intermediate_size: {}",
        hidden_size, intermediate_size
    );
    println!("n_tokens: {}", n_tokens);
    println!();

    // Create test input
    let input: Vec<f32> =
        (0..n_tokens * hidden_size).map(|i| (i as f32 * 0.001) % 1.0).collect();

    // === Phase 1: Input Quantization ===
    println!("=== Phase 1: Input Quantization ===");

    let iterations = 20;
    let mut times = Vec::new();

    for _ in 0..iterations {
        let start = Instant::now();
        let mut quant_buf = infer_train::inference::QuantizedInputBatch::new();
        infer_train::inference::quantize_input_batch(
            &input,
            hidden_size,
            n_tokens,
            infer_train::types::QuantType::Q5_K,
            &mut quant_buf,
        )
        .unwrap();
        times.push(start.elapsed().as_micros() as u64);
    }
    times.sort();
    let quant_time_total = times[iterations / 2];
    println!("Input quantization (F32 -> Q8_K): {} µs", quant_time_total);

    // === Phase 2: Repack Input ===
    println!("\n=== Phase 2: Repack Input ===");
    let mut quant_buf = infer_train::inference::QuantizedInputBatch::new();
    infer_train::inference::quantize_input_batch(
        &input,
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
        times.push(start.elapsed().as_micros() as u64);
    }
    times.sort();
    let repack_time = times[iterations / 2];
    println!("Input repack (Q8_K -> Q8_Kx4): {} µs", repack_time);

    // === Phase 3: GEMM Operations ===
    println!("\n=== Phase 3: Run Prefill ===");

    // Force weight repack by running once
    let prompt_tokens: Vec<u32> = (0..n_tokens).map(|_| 1).collect();
    let _ = executor.forward_batch(&prompt_tokens);

    // Measure full prefill time
    times.clear();
    for _ in 0..iterations {
        let start = Instant::now();
        let _ = executor.forward_batch(&prompt_tokens);
        times.push(start.elapsed().as_micros() as u64);
    }
    times.sort();
    let prefill_time = times[iterations / 2];
    println!("Full prefill time: {} ms", prefill_time as f64 / 1000.0);

    // === Summary ===
    println!("\n=== Summary ===");
    let quant_overhead = quant_time_total + repack_time;
    println!("Quantization + Repack overhead per layer: {} µs", quant_overhead);
    println!(
        "Total quant/repack overhead 28 layers: {} ms",
        quant_overhead * 28 / 1000
    );

    // Compare with fused approach
    println!("\nPotential savings with fused quantization:");
    println!(
        "  Current: {} µs (quant) + {} µs (repack) = {} µs",
        quant_time_total, repack_time, quant_overhead
    );
    println!(
        "  With fused (estimated): ~{} µs (one step)",
        (quant_time_total + repack_time / 2) / 2
    );
    println!("  Savings per layer: ~{} µs", repack_time + quant_time_total / 2);
    println!(
        "  Savings total: ~{} ms",
        (repack_time + quant_time_total / 2) * 28 / 1000
    );
}

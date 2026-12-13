//! 逐层 GEMM 性能测量
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: {} <model.gguf>", args[0]);
        std::process::exit(1);
    }
    let model_path = &args[1];

    // 加载模型
    let gguf = infer_train::gguf::GgufFile::load(model_path).unwrap();
    let mut model = infer_train::model::SimpleModel::load(
        model_path,
        infer_train::tokenizer::Tokenizer::new(),
    )
    .unwrap();
    let config = model.config().clone();

    let n_tokens = 512;
    let hidden_size = config.hidden_size;
    let intermediate_size = config.intermediate_size;

    println!("=== GEMM Performance Measurement ===");
    println!("Model: {}", model_path);
    println!(
        "hidden_size: {}, intermediate_size: {}, n_tokens: {}",
        hidden_size, intermediate_size, n_tokens
    );

    // 创建执行器
    let executor =
        infer_train::inference::forward::ForwardExecutor::new(model.clone());

    // 创建测试输入
    let input_len = n_tokens * hidden_size;
    let input: Vec<f32> =
        (0..input_len).map(|i| (i as f32 * 0.001) % 1.0).collect();

    // 量化输入
    let mut quant_buf =
        infer_train::inference::forward::QuantBufferBatch::new();
    infer_train::inference::forward::quantize_input_batch(
        &input,
        hidden_size,
        n_tokens,
        infer_train::types::QuantType::Q5_K,
        &mut quant_buf,
    )
    .unwrap();

    let quant_format = quant_buf.active;

    // 输出缓冲区
    let mut gate_out = vec![0.0f32; n_tokens * intermediate_size];
    let mut up_out = vec![0.0f32; n_tokens * intermediate_size];
    let mut down_out = vec![0.0f32; n_tokens * hidden_size];

    // Gate/Up GEMM
    println!("\n--- Gate/Up GEMM ---");
    println!(
        "Input: {} x {} -> Output: {} x {}",
        n_tokens, hidden_size, n_tokens, intermediate_size
    );

    // 预热
    for _ in 0..3 {
        let _ = executor.linear_gemm_batch_graph(
            quant_format,
            hidden_size,
            n_tokens,
            &["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"],
            &mut [&mut gate_out.clone(), &mut up_out.clone()],
        );
    }

    // 测量
    let iterations = 20;
    let mut times = Vec::new();
    for _ in 0..iterations {
        let start = Instant::now();
        let _ = executor.linear_gemm_batch_graph(
            quant_format,
            hidden_size,
            n_tokens,
            &["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"],
            &mut [&mut gate_out.clone(), &mut up_out.clone()],
        );
        times.push(start.elapsed().as_micros() as f64);
    }

    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median_time = times[iterations / 2];

    // GFLOPS: 2 * M * N * K for each GEMM
    let gate_flops =
        2.0 * intermediate_size as f64 * hidden_size as f64 * n_tokens as f64;
    let up_flops = gate_flops;
    let total_flops = gate_flops + up_flops;
    let gflops = total_flops / (median_time * 1000.0);

    println!("Median time: {:.2} µs", median_time);
    println!("GFLOPS: {:.1}", gflops);
    println!(
        "Time per layer (28 layers): {:.2} ms",
        median_time * 28.0 / 1000.0
    );

    // Down GEMM (需要不同的输入尺寸)
    println!("\n--- Down GEMM ---");
    println!(
        "Input: {} x {} -> Output: {} x {}",
        n_tokens, intermediate_size, n_tokens, hidden_size
    );

    // 量化 down 输入
    let down_input: Vec<f32> = (0..n_tokens * intermediate_size)
        .map(|i| (i as f32 * 0.001) % 1.0)
        .collect();
    let mut down_quant_buf =
        infer_train::inference::forward::QuantBufferBatch::new();
    infer_train::inference::forward::quantize_input_batch(
        &down_input,
        intermediate_size,
        n_tokens,
        infer_train::types::QuantType::Q5_K,
        &mut down_quant_buf,
    )
    .unwrap();

    let down_quant_format = down_quant_buf.active;

    // 预热
    for _ in 0..3 {
        let _ = executor.linear_gemm_batch_graph(
            down_quant_format,
            intermediate_size,
            n_tokens,
            &["blk.0.ffn_down.weight"],
            &mut [&mut down_out.clone()],
        );
    }

    // 测量
    let mut down_times = Vec::new();
    for _ in 0..iterations {
        let start = Instant::now();
        let _ = executor.linear_gemm_batch_graph(
            down_quant_format,
            intermediate_size,
            n_tokens,
            &["blk.0.ffn_down.weight"],
            &mut [&mut down_out.clone()],
        );
        down_times.push(start.elapsed().as_micros() as f64);
    }

    down_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let down_median = down_times[iterations / 2];

    let down_flops =
        2.0 * hidden_size as f64 * intermediate_size as f64 * n_tokens as f64;
    let down_gflops = down_flops / (down_median * 1000.0);

    println!("Median time: {:.2} µs", down_median);
    println!("GFLOPS: {:.1}", down_gflops);
    println!(
        "Time per layer (28 layers): {:.2} ms",
        down_median * 28.0 / 1000.0
    );

    // 总计
    println!("\n--- Total FFN GEMM ---");
    let total_time = (median_time + down_median) * 28.0 / 1000.0;
    let total_gflops =
        (total_flops + down_flops) * 28.0 / (total_time * 1000.0);
    println!("Total FFN GEMM time: {:.2} ms", total_time);
    println!("Average GFLOPS: {:.1}", total_gflops);
}

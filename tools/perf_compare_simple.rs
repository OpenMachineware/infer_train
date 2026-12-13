// Simple performance comparison
use std::time::Instant;

fn main() {
    println!("=== Simple Performance Analysis ===\n");

    let model_path = "Qwen3-0.6B-UD-Q4_K_XL.gguf";

    // Load model once
    let gguf = infer_train::model::GGUFFile::load(model_path)
        .expect("Failed to load GGUF");
    let meta =
        gguf.tokenizer_metadata().expect("Failed to get tokenizer metadata");
    let tokenizer = infer_train::tokenizer::create_tokenizer(meta)
        .expect("Failed to create tokenizer");
    let model =
        infer_train::inference::SimpleModel::load(model_path, tokenizer)
            .expect("Failed to load model");

    let mut executor =
        infer_train::inference::ForwardExecutor::new_with_threads(model, 4, 4);

    // Warmup
    let warmup_tokens: Vec<u32> = (0..64).map(|_| 1).collect();
    let _ = executor.forward_batch(&warmup_tokens);
    for _ in 0..32 {
        let _ = executor.forward(1u32);
    }

    println!("After warmup:");

    // Measure prefill
    let prompt_tokens: Vec<u32> = (0..512).map(|_| 1).collect();
    let mut prefill_times = Vec::new();
    for _ in 0..5 {
        // Reset executor
        let gguf = infer_train::model::GGUFFile::load(model_path)
            .expect("Failed to load GGUF");
        let meta = gguf
            .tokenizer_metadata()
            .expect("Failed to get tokenizer metadata");
        let tokenizer = infer_train::tokenizer::create_tokenizer(meta)
            .expect("Failed to create tokenizer");
        let model =
            infer_train::inference::SimpleModel::load(model_path, tokenizer)
                .expect("Failed to load model");
        let mut exec =
            infer_train::inference::ForwardExecutor::new_with_threads(
                model, 4, 4,
            );

        let start = Instant::now();
        let _ = exec.forward_batch(&prompt_tokens);
        let elapsed = start.elapsed();
        prefill_times.push(elapsed.as_millis() as f64);
    }

    let avg_prefill =
        prefill_times.iter().sum::<f64>() / prefill_times.len() as f64;
    let prefill_tps = 512.0 / (avg_prefill / 1000.0);
    println!(
        "Prefill (512 tokens): {:.2} ms avg, {:.2} t/s",
        avg_prefill, prefill_tps
    );

    // Measure decode
    let mut decode_times = Vec::new();
    for _ in 0..5 {
        let gguf = infer_train::model::GGUFFile::load(model_path)
            .expect("Failed to load GGUF");
        let meta = gguf
            .tokenizer_metadata()
            .expect("Failed to get tokenizer metadata");
        let tokenizer = infer_train::tokenizer::create_tokenizer(meta)
            .expect("Failed to create tokenizer");
        let model =
            infer_train::inference::SimpleModel::load(model_path, tokenizer)
                .expect("Failed to load model");
        let mut exec =
            infer_train::inference::ForwardExecutor::new_with_threads(
                model, 4, 4,
            );

        // Prefill first
        let _ = exec.forward_batch(&prompt_tokens);

        // Measure decode
        let start = Instant::now();
        for _ in 0..32 {
            let _ = exec.forward(1u32);
        }
        let elapsed = start.elapsed();
        decode_times.push(elapsed.as_millis() as f64);
    }

    let avg_decode =
        decode_times.iter().sum::<f64>() / decode_times.len() as f64;
    let decode_tps = 32.0 / (avg_decode / 1000.0);
    println!(
        "Decode (32 tokens): {:.2} ms avg, {:.2} t/s",
        avg_decode, decode_tps
    );

    println!("\n=== Compare with reference ===");
    println!("reference: prefill 473.59 t/s, decode 136.13 t/s");
    println!(
        "Ratio: prefill {:.2}x, decode {:.2}x",
        prefill_tps / 473.59,
        decode_tps / 136.13
    );
}

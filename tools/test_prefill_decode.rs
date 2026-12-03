// Test prefill vs decode performance
use infer_train::inference::{ForwardExecutor, SimpleModel};
use infer_train::model::GgufFile;
use infer_train::tokenizer::create_tokenizer;
use std::time::Instant;

fn main() {
    let model_path = std::env::args().nth(1).expect("need model path");

    let gguf = GgufFile::load(&model_path).expect("Failed to load GGUF");
    let meta =
        gguf.tokenizer_metadata().expect("Failed to get tokenizer metadata");
    let tokenizer = create_tokenizer(meta).expect("Failed to create tokenizer");
    let model = SimpleModel::load(&model_path, tokenizer)
        .expect("Failed to load model");

    let mut executor = ForwardExecutor::new_with_threads(model, 8, 8);

    // Test 1: Decode only
    println!("=== Test 1: Decode only ===");
    let start = Instant::now();
    for _ in 0..128 {
        executor.forward(1).unwrap();
    }
    let decode_only = start.elapsed().as_millis();
    println!(
        "Decode only: {} ms, {:.2} t/s",
        decode_only,
        128000.0 / decode_only as f64
    );

    // Reset
    executor.reset();

    // Test 2: Prefill + Decode
    println!("\n=== Test 2: Prefill + Decode ===");
    let prompt: Vec<u32> = (0..512).map(|_| 1).collect();

    let start = Instant::now();
    executor.forward_batch(&prompt).unwrap();
    let prefill_time = start.elapsed().as_millis();
    println!(
        "Prefill: {} ms, {:.2} t/s",
        prefill_time,
        512000.0 / prefill_time as f64
    );

    // Now test decode after prefill
    let start = Instant::now();
    for _ in 0..128 {
        executor.forward(1).unwrap();
    }
    let decode_after_prefill = start.elapsed().as_millis();
    println!(
        "Decode after prefill: {} ms, {:.2} t/s",
        decode_after_prefill,
        128000.0 / decode_after_prefill as f64
    );

    // Reset and test decode again
    executor.reset();
    let start = Instant::now();
    for _ in 0..128 {
        executor.forward(1).unwrap();
    }
    let decode_after_reset = start.elapsed().as_millis();
    println!(
        "Decode after reset: {} ms, {:.2} t/s",
        decode_after_reset,
        128000.0 / decode_after_reset as f64
    );
}

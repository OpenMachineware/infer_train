// Test decode performance with different KV cache lengths
use infer_train::inference::{ForwardExecutor, SimpleModel};
use infer_train::model::GGUFFile;
use infer_train::tokenizer::create_tokenizer;
use std::time::Instant;

fn test_with_kv_len(model_path: &str, kv_len: usize) -> f64 {
    let gguf = GGUFFile::load(model_path).expect("Failed to load GGUF");
    let meta =
        gguf.tokenizer_metadata().expect("Failed to get tokenizer metadata");
    let tokenizer = create_tokenizer(meta).expect("Failed to create tokenizer");
    let model =
        SimpleModel::load(model_path, tokenizer).expect("Failed to load model");
    let mut executor = ForwardExecutor::new_with_threads(model, 8, 8);

    // Fill KV cache
    if kv_len > 0 {
        let prompt: Vec<u32> = (0..kv_len).map(|_| 1).collect();
        executor.forward_batch(&prompt).unwrap();
    }

    // Measure decode
    let start = Instant::now();
    for _ in 0..64 {
        executor.forward(1).unwrap();
    }
    let time_ms = start.elapsed().as_millis() as f64;
    64000.0 / time_ms
}

fn main() {
    let model_path = std::env::args().nth(1).expect("need model path");

    // Test decode with different KV cache lengths
    for kv_len in [0, 256, 512] {
        let tps = test_with_kv_len(&model_path, kv_len);
        println!("KV len={} decode: {:.2} t/s", kv_len, tps);
    }
}

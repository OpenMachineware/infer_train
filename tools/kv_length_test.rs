// Test decode performance at different KV lengths
use infer_train::inference::{ForwardExecutor, SimpleModel};
use infer_train::model::GGUFFile;
use infer_train::tokenizer::create_tokenizer;
use std::time::Instant;

fn main() {
    let model_path = std::env::args().nth(1).expect("need model path");

    let gguf = GGUFFile::load(&model_path).expect("Failed to load GGUF");
    let meta =
        gguf.tokenizer_metadata().expect("Failed to get tokenizer metadata");
    let tokenizer = create_tokenizer(meta).expect("Failed to create tokenizer");
    let model = SimpleModel::load(&model_path, tokenizer)
        .expect("Failed to load model");

    let mut executor = ForwardExecutor::new_with_threads(model, 8, 8);

    // Test decode performance at different KV lengths
    for prefill_len in [0, 64, 128, 256, 512, 1024] {
        executor.reset();

        if prefill_len > 0 {
            let prompt: Vec<u32> = (0..prefill_len).map(|_| 1).collect();
            executor.forward_batch(&prompt).unwrap();
        }

        // Measure decode speed for 64 tokens
        let n_decode = 64;
        let start = Instant::now();
        for _ in 0..n_decode {
            executor.forward(1).unwrap();
        }
        let elapsed = start.elapsed().as_millis();
        let tps = (n_decode as f64) * 1000.0 / elapsed as f64;

        println!(
            "KV len {}: {:.2} t/s ({} ms for {} tokens)",
            prefill_len + n_decode,
            tps,
            elapsed,
            n_decode
        );
    }
}

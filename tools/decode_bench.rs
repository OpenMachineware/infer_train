// Decode benchmark: test full inference performance
// Compare our implementation with reference

use clap::Parser;
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::inference::{ForwardExecutor, SimpleModel};
#[cfg(target_arch = "aarch64")]
use infer_train::model::GgufFile;
#[cfg(target_arch = "aarch64")]
use infer_train::tokenizer::create_tokenizer;

#[derive(Parser)]
struct Args {
    /// Model path (GGUF file)
    #[arg(short, long)]
    model: String,

    /// Number of decode steps
    #[arg(short, long, default_value = "128")]
    steps: usize,

    /// Number of threads
    #[arg(short, long, default_value = "8")]
    threads: usize,
}

#[cfg(target_arch = "aarch64")]
fn main() {
    let args = Args::parse();

    println!("=== Decode Benchmark ===");
    println!("Model: {}", args.model);
    println!("Steps: {}", args.steps);
    println!("Threads: {}", args.threads);
    println!();

    // Load model with tokenizer
    let gguf = GgufFile::load(&args.model).expect("Failed to load GGUF");
    let meta =
        gguf.tokenizer_metadata().expect("Failed to get tokenizer metadata");
    let tokenizer = create_tokenizer(meta).expect("Failed to create tokenizer");
    let model = SimpleModel::load(&args.model, tokenizer)
        .expect("Failed to load model");

    println!("Model config:");
    println!("  hidden_size: {}", model.config().hidden_size);
    println!("  intermediate_size: {}", model.config().intermediate_size);
    println!("  n_heads: {}", model.config().n_heads);
    println!("  n_kv_heads: {}", model.config().n_kv_heads);
    println!("  n_layers: {}", model.config().n_layers);
    println!("  vocab_size: {}", model.config().vocab_size);
    println!();

    // Create executor with specified threads
    let mut executor =
        ForwardExecutor::new_with_threads(model, args.threads, args.threads);

    // Warmup: generate a few tokens
    let mut token = 0u32; // Start with token 0
    for _ in 0..10 {
        let logits = executor.forward(token).expect("Forward failed");
        // Find argmax for next token (dummy)
        token = logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
    }

    // Reset for benchmark
    executor.reset();

    // Benchmark decode
    token = 0;
    let start = Instant::now();
    for _ in 0..args.steps {
        let logits = executor.forward(token).expect("Forward failed");
        // Find argmax for next token
        token = logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
    }
    let elapsed = start.elapsed();

    println!("=== Results ===");
    println!("Total time: {:.2} ms", elapsed.as_secs_f64() * 1000.0);
    println!(
        "Time per token: {:.2} ms",
        elapsed.as_secs_f64() * 1000.0 / args.steps as f64
    );
    println!(
        "Tokens per second: {:.2}",
        args.steps as f64 / elapsed.as_secs_f64()
    );
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

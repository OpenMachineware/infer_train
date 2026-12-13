// Trace thread usage in prefill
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
    #[arg(short, long)]
    model: String,
    #[arg(short, long, default_value = "512")]
    tokens: usize,
}

#[cfg(target_arch = "aarch64")]
fn main() {
    let args = Args::parse();

    println!("=== Thread Trace Test ===");
    println!(
        "optimal_threads: {}",
        infer_train::backend::thread_pool::optimal_threads()
    );
    println!(
        "num_cpus: {}",
        std::thread::available_parallelism().map(|p| p.get()).unwrap_or(1)
    );
    println!();

    // Test with different thread counts
    for n_threads in [1, 4, 8] {
        println!("=== Testing with {} threads ===", n_threads);

        // Reload model for each test to ensure clean state
        let gguf = GgufFile::load(&args.model).expect("Failed to load GGUF");
        let meta = gguf
            .tokenizer_metadata()
            .expect("Failed to get tokenizer metadata");
        let tokenizer =
            create_tokenizer(meta).expect("Failed to create tokenizer");
        let model = SimpleModel::load(&args.model, tokenizer)
            .expect("Failed to load model");

        let mut executor =
            ForwardExecutor::new_with_threads(model, n_threads, n_threads);
        executor.enable_timing();

        // Warmup
        let prompt: Vec<u32> = (0..64).map(|_| 1).collect();
        executor.forward_batch(&prompt).ok();

        // Real test
        let prompt: Vec<u32> = (0..args.tokens).map(|_| 1).collect();
        let start = Instant::now();
        executor.forward_batch(&prompt).expect("Prefill failed");
        let elapsed = start.elapsed();

        println!("Total time: {:?}", elapsed);
        println!(
            "n_threads: {}, n_threads_batch: {}",
            executor.n_threads, executor.n_threads_batch
        );

        if let Some(timing) = executor.timing() {
            if let Some(op) = timing.ops.get("gate_up_proj") {
                println!(
                    "gate_up_proj: count={}, avg={:.1}us",
                    op.count,
                    op.avg_us()
                );
            }
            if let Some(op) = timing.ops.get("down_proj") {
                println!(
                    "down_proj: count={}, avg={:.1}us",
                    op.count,
                    op.avg_us()
                );
            }
        }
        println!();
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

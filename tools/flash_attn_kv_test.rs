// Test flash attention performance at different KV lengths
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
}

#[cfg(target_arch = "aarch64")]
fn main() {
    let args = Args::parse();

    let gguf = GgufFile::load(&args.model).expect("Failed to load GGUF");
    let meta =
        gguf.tokenizer_metadata().expect("Failed to get tokenizer metadata");
    let tokenizer = create_tokenizer(meta).expect("Failed to create tokenizer");
    let model = SimpleModel::load(&args.model, tokenizer)
        .expect("Failed to load model");

    let mut executor = ForwardExecutor::new_with_threads(model, 8, 8);
    executor.enable_timing();

    println!("=== Flash Attention Performance at Different KV Lengths ===\n");

    // Test at different KV lengths
    let kv_lengths = [0, 64, 128, 256, 512];

    for &target_kv in &kv_lengths {
        // Reset and fill KV to target length
        executor.reset();

        if target_kv > 0 {
            let prompt: Vec<u32> = (0..target_kv).map(|_| 1).collect();
            executor.forward_batch(&prompt).expect("Prefill failed");
        }

        // Measure decode step
        let start = Instant::now();
        for _ in 0..32 {
            executor.forward(1).expect("Decode failed");
        }
        let elapsed = start.elapsed();
        let ms_per_token = elapsed.as_millis() as f64 / 32.0;

        // Get flash_attn timing
        let mut flash_attn_time = 0.0;
        if let Some(ref timing) = executor.timing() {
            if let Some(op) = timing.ops.get("flash_attn") {
                flash_attn_time = op.avg_us();
            }
        }

        println!(
            "KV={}: {:.2} ms/token, flash_attn avg={:.1}us",
            target_kv, ms_per_token, flash_attn_time
        );
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

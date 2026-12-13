// Detailed decode performance breakdown at different KV lengths
use clap::Parser;
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::inference::{ForwardExecutor, SimpleModel};
#[cfg(target_arch = "aarch64")]
use infer_train::model::GGUFFile;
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

    let gguf = GGUFFile::load(&args.model).expect("Failed to load GGUF");
    let meta =
        gguf.tokenizer_metadata().expect("Failed to get tokenizer metadata");
    let tokenizer = create_tokenizer(meta).expect("Failed to create tokenizer");
    let model = SimpleModel::load(&args.model, tokenizer)
        .expect("Failed to load model");

    println!("=== Decode Performance Breakdown ===\n");

    // Test at KV=512
    let mut executor = ForwardExecutor::new_with_threads(model, 8, 8);

    // Fill KV first (no timing)
    let prompt: Vec<u32> = (0..512).map(|_| 1).collect();
    executor.forward_batch(&prompt).expect("Prefill failed");

    // Enable timing after prefill to only measure decode
    executor.enable_timing();

    let start = Instant::now();
    for _ in 0..32 {
        executor.forward(1).expect("Decode failed");
    }
    let elapsed = start.elapsed();

    println!("KV=512 (decode only timing)");
    println!("  Total: {:.2} ms/token", elapsed.as_millis() as f64 / 32.0);

    if let Some(timing) = executor.timing() {
        let mut ops: Vec<_> = timing.ops.iter().collect();
        ops.sort_by(|a, b| b.1.count.cmp(&a.1.count));

        for (name, op) in ops.iter().take(15) {
            println!(
                "  {}: count={}, avg={:.1}us, total={}us",
                name,
                op.count,
                op.avg_us(),
                op.count as u64 * op.avg_us() as u64
            );
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

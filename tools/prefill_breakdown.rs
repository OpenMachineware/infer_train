// Prefill timing breakdown
use clap::Parser;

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
    #[arg(short, long, default_value = "512")]
    tokens: usize,
}

#[cfg(target_arch = "aarch64")]
fn main() {
    #[cfg(feature = "debug-log")]
    env_logger::init();

    let args = Args::parse();

    let gguf = GGUFFile::load(&args.model).expect("Failed to load GGUF");
    let meta =
        gguf.tokenizer_metadata().expect("Failed to get tokenizer metadata");
    let tokenizer = create_tokenizer(meta).expect("Failed to create tokenizer");
    let model = SimpleModel::load(&args.model, tokenizer)
        .expect("Failed to load model");

    println!("=== Prefill Timing Breakdown ===");
    println!("Tokens: {}\n", args.tokens);

    let mut executor = ForwardExecutor::new_with_threads(model, 8, 8);
    executor.enable_timing();

    let prompt: Vec<u32> = (0..args.tokens).map(|_| 1).collect();
    executor.forward_batch(&prompt).expect("Prefill failed");

    if let Some(timing) = executor.timing() {
        let mut ops: Vec<_> = timing.ops.iter().collect();
        ops.sort_by(|a, b| b.1.count.cmp(&a.1.count));

        let total_time: u64 = ops
            .iter()
            .map(|(_, op)| op.count as u64 * op.avg_us() as u64)
            .sum();

        println!("Total time: {} ms\n", total_time / 1000);
        println!("Operation breakdown:");

        for (name, op) in ops.iter() {
            let total_us = op.count as u64 * op.avg_us() as u64;
            let pct = total_us as f64 / total_time as f64 * 100.0;
            if pct > 0.1 {
                println!(
                    "  {}: count={}, avg={:.1}us, total={}ms ({:.1}%)",
                    name,
                    op.count,
                    op.avg_us(),
                    total_us / 1000,
                    pct
                );
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

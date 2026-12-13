// Detailed per-layer timing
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
    #[arg(short, long, default_value = "0")]
    prefill: usize,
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

    let mut executor = ForwardExecutor::new_with_threads(model, 8, 8);

    // Prefill if requested
    if args.prefill > 0 {
        let prompt: Vec<u32> = (0..args.prefill).map(|_| 1).collect();
        executor.forward_batch(&prompt).expect("Prefill failed");
    }

    executor.enable_timing();

    // Run 10 decode steps
    for step in 0..10 {
        let _ = executor.forward(step as u32).expect("Forward failed");
    }

    // Check per-operation timing
    if let Some(ref timing) = executor.timing() {
        println!(
            "=== Per-Operation Timing (KV len={} + 10 decode) ===",
            args.prefill
        );
        for (name, op) in &timing.ops {
            if name.starts_with("gemv")
                || name.starts_with("output")
                || name.starts_with("flash")
                || name.starts_with("attn")
            {
                println!(
                    "{}: count={}, avg={:.1}us, min={}us, max={}us",
                    name,
                    op.count,
                    op.avg_us(),
                    op.min_us,
                    op.max_us
                );
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

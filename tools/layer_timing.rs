// Per-layer timing analysis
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
    #[arg(short, long, default_value = "1")]
    steps: usize,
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
    executor.enable_timing();

    println!("=== Per-Layer Timing Analysis ===");
    println!("Steps: {}", args.steps);
    println!();

    for step in 0..args.steps {
        println!("Step {}:", step);
        let _ = executor.forward(step as u32).expect("Forward failed");

        if let Some(ref timing) = executor.timing() {
            for (name, op) in &timing.ops {
                if name.starts_with("gemv") || name.starts_with("output") {
                    println!(
                        "  {} min={}us max={}us",
                        name, op.min_us, op.max_us
                    );
                }
            }
        }
        executor.reset();
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

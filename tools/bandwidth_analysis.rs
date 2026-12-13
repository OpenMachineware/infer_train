// Bandwidth utilization analysis
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::inference::{ForwardExecutor, SimpleModel};
#[cfg(target_arch = "aarch64")]
use infer_train::model::GGUFFile;
#[cfg(target_arch = "aarch64")]
use infer_train::tokenizer::create_tokenizer;

#[cfg(target_arch = "aarch64")]
use clap::Parser;

#[cfg(target_arch = "aarch64")]
#[derive(Parser)]
struct Args {
    #[arg(short, long)]
    model: String,
    #[arg(short, long, default_value = "10")]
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

    // Run warmup
    for _ in 0..5 {
        let _ = executor.forward(0).expect("Forward failed");
    }
    executor.reset();

    // Run benchmark
    for _ in 0..args.steps {
        let _ = executor.forward(0).expect("Forward failed");
    }

    // Calculate bandwidth
    // 1.5B model: ~1.2GB weights, each token reads all weights once
    // Theoretical bandwidth on M1: ~100 GB/s
    // Expected time for pure memory bound: 1.2GB / 100GB/s = 12ms per token

    let model_size_gb = 1.2;
    let theoretical_bw_gbps = 100.0;
    let theoretical_min_ms = model_size_gb / theoretical_bw_gbps * 1000.0;

    println!("\n=== Bandwidth Analysis ===");
    println!("Model size: ~{} GB", model_size_gb);
    println!("Theoretical bandwidth: {} GB/s", theoretical_bw_gbps);
    println!("Theoretical min time: {:.2} ms/token", theoretical_min_ms);

    if let Some(ref timing) = executor.timing() {
        let total_us: u64 = timing.ops.values().map(|o| o.total_us).sum();
        let total_ms = total_us as f64 / 1000.0 / args.steps as f64;

        let actual_bw = model_size_gb / (total_ms / 1000.0);
        let bw_utilization = actual_bw / theoretical_bw_gbps * 100.0;

        println!("Actual time: {:.2} ms/token", total_ms);
        println!("Actual bandwidth: {:.1} GB/s", actual_bw);
        println!("Bandwidth utilization: {:.1}%", bw_utilization);

        println!("\n=== Per-Operation Breakdown ===");
        let mut ops: Vec<_> = timing.ops.values().collect();
        ops.sort_by(|a, b| b.total_us.cmp(&a.total_us));

        for op in &ops {
            let pct = op.total_us as f64 / total_us as f64 * 100.0;
            println!(
                "{:<20} {:>8.1}% ({:.1} us/layer)",
                op.name,
                pct,
                op.avg_us()
            );
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

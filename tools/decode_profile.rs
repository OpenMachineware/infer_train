// Decode performance profiling
// Identify bottlenecks in the forward pass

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
    #[arg(short, long, default_value = "32")]
    steps: usize,
    #[arg(short, long, default_value = "8")]
    threads: usize,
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

    let mut executor =
        ForwardExecutor::new_with_threads(model, args.threads, args.threads);
    executor.enable_timing();

    // Warmup
    for _ in 0..5 {
        let _ = executor.forward(0).expect("Forward failed");
    }
    executor.reset();

    // Profiled decode
    let mut token = 0u32;
    let start = Instant::now();
    for _ in 0..args.steps {
        let logits = executor.forward(token).expect("Forward failed");
        token = logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
    }
    let total = start.elapsed();

    // Print timing breakdown
    println!("=== Decode Performance Profile ===");
    println!("Steps: {}", args.steps);
    println!("Threads: {}", args.threads);
    println!();
    println!("Total time: {:.2} ms", total.as_secs_f64() * 1000.0);
    println!(
        "Time per token: {:.2} ms",
        total.as_secs_f64() * 1000.0 / args.steps as f64
    );
    println!("Tokens/s: {:.2}", args.steps as f64 / total.as_secs_f64());
    println!();

    // Print timing breakdown
    let timing = executor.timing();
    if let Some(ref t) = timing {
        if !t.ops.is_empty() {
            println!("=== Operation Timing ===");
            println!(
                "{:<20} {:>10} {:>10} {:>10} {:>10}",
                "Op", "Total(ms)", "Avg(us)", "Min(us)", "Max(us)"
            );
            println!("{}", "-".repeat(70));

            let ops: Vec<_> = t.ops.values().collect();
            let total_us = ops.iter().map(|o| o.total_us).sum::<u64>();

            for op in &ops {
                let pct = 100.0 * op.total_us as f64 / total_us as f64;
                println!(
                    "{:<20} {:>10.2} {:>10.2} {:>10} {:>10}",
                    op.name,
                    op.total_us as f64 / 1000.0,
                    op.avg_us(),
                    op.min_us,
                    op.max_us
                );
            }

            let measured_us: u64 = ops.iter().map(|o| o.total_us).sum();
            let unaccounted = total.as_micros() as u64 - measured_us;
            if unaccounted > 0 {
                let pct = 100.0 * unaccounted as f64 / total.as_micros() as f64;
                println!(
                    "{:<20} {:>10.2} {:>10.2} {:>9.1}%",
                    "(unaccounted)",
                    unaccounted as f64 / 1000.0,
                    unaccounted as f64 / args.steps as f64,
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

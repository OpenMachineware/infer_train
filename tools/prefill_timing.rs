// Prefill timing analysis tool
// Measures absolute time for each operation in prefill phase

use clap::Parser;
use std::time::Instant;

use infer_train::inference::SimpleModel;
use infer_train::model::GGUFFile;
use infer_train::tokenizer::create_tokenizer;
use infer_train::types::KvCacheType;

#[derive(Parser)]
struct Args {
    /// Model path
    #[arg(short = 'm', long)]
    model: String,

    /// Number of prompt tokens
    #[arg(short = 'p', long, default_value = "512")]
    n_prompt: usize,

    /// Number of threads
    #[arg(short = 't', long, default_value = "8")]
    threads: usize,

    /// Number of iterations
    #[arg(short = 'r', long, default_value = "3")]
    reps: usize,

    /// KV cache type
    #[arg(long, default_value = "f16")]
    kv_type: String,
}

fn main() {
    let args = Args::parse();

    let kv_cache_type =
        KvCacheType::from_str(&args.kv_type).unwrap_or_else(|| {
            panic!("Invalid KV type: {}. Use 'f16' or 'q8_0'", args.kv_type)
        });

    // Load model
    let gguf = GGUFFile::load(&args.model).expect("Failed to load GGUF");
    let meta =
        gguf.tokenizer_metadata().expect("Failed to get tokenizer metadata");
    let tokenizer = create_tokenizer(meta).expect("Failed to create tokenizer");
    let model = SimpleModel::load(&args.model, tokenizer)
        .expect("Failed to load model");

    let config = model.config();
    let n_layers = config.n_layers;
    let hidden_size = config.hidden_size;
    let n_heads = config.n_heads;
    let n_kv_heads = config.n_kv_heads;
    let head_dim = config.head_dim;
    let intermediate_size = config.intermediate_size;

    println!("=== Model Config ===");
    println!("n_layers: {}", n_layers);
    println!("hidden_size: {}", hidden_size);
    println!("n_heads: {}", n_heads);
    println!("n_kv_heads: {}", n_kv_heads);
    println!("head_dim: {}", head_dim);
    println!("intermediate_size: {}", intermediate_size);
    println!("n_prompt: {}", args.n_prompt);
    println!("threads: {}", args.threads);
    println!("kv_type: {}", args.kv_type);
    println!();

    // Create prompt tokens
    let prompt_tokens: Vec<u32> = (0..args.n_prompt).map(|_| 1).collect();

    // Create executor with timing enabled
    let mut executor =
        infer_train::inference::ForwardExecutor::new_with_threads_and_kv_type(
            model,
            args.threads,
            args.threads,
            kv_cache_type,
        );
    executor.enable_timing();

    // Warmup
    let _ = executor.forward_batch(&prompt_tokens);
    executor.reset();

    // Measure prefill time with detailed breakdown
    let mut total_times = Vec::new();

    for rep in 0..args.reps {
        executor.reset();
        let total_start = Instant::now();

        executor.forward_batch(&prompt_tokens).expect("Prefill failed");
        let total_time = total_start.elapsed().as_micros() as f64 / 1000.0;

        total_times.push(total_time);
        println!("Rep {}: total = {:.2} ms", rep + 1, total_time);
    }

    // Get timing breakdown from executor
    if let Some(timing) = executor.timing() {
        println!();
        println!(
            "=== Per-Operation Timing (prefill only, {} iterations) ===",
            args.reps
        );
        timing.print_summary();
    }

    // Calculate layer-level breakdown
    println!();
    println!("=== Analysis ===");

    let avg_total = total_times.iter().sum::<f64>() / total_times.len() as f64;
    let tps = args.n_prompt as f64 / (avg_total / 1000.0);

    println!("Average total time: {:.2} ms", avg_total);
    println!("Throughput: {:.2} t/s", tps);

    // Estimate time per layer
    if let Some(timing) = executor.timing() {
        let ops = &timing.ops;

        // Get attention and FFN times (use actual key names from timing output)
        let attn_time = ops
            .get("attention")
            .map(|t| t.total_us as f64 / 1000.0)
            .unwrap_or(0.0);
        let gate_up_time = ops
            .get("gate_up_proj")
            .map(|t| t.total_us as f64 / 1000.0)
            .unwrap_or(0.0);
        let down_time = ops
            .get("down_proj")
            .map(|t| t.total_us as f64 / 1000.0)
            .unwrap_or(0.0);
        let qkv_time = ops
            .get("qkv_proj")
            .map(|t| t.total_us as f64 / 1000.0)
            .unwrap_or(0.0);
        let o_proj_time = ops
            .get("o_proj")
            .map(|t| t.total_us as f64 / 1000.0)
            .unwrap_or(0.0);
        let output_time = ops
            .get("output_proj")
            .map(|t| t.total_us as f64 / 1000.0)
            .unwrap_or(0.0);
        let norm_time = ops
            .get("attn_norm")
            .map(|t| t.total_us as f64 / 1000.0)
            .unwrap_or(0.0)
            + ops
                .get("ffn_norm")
                .map(|t| t.total_us as f64 / 1000.0)
                .unwrap_or(0.0);
        let swiglu_time = ops
            .get("swiglu")
            .map(|t| t.total_us as f64 / 1000.0)
            .unwrap_or(0.0);
        let rope_time =
            ops.get("rope").map(|t| t.total_us as f64 / 1000.0).unwrap_or(0.0);
        let qk_norm_time = ops
            .get("qk_norm")
            .map(|t| t.total_us as f64 / 1000.0)
            .unwrap_or(0.0);
        let kv_cache_time = ops
            .get("kv_cache")
            .map(|t| t.total_us as f64 / 1000.0)
            .unwrap_or(0.0);

        let ffn_total = gate_up_time + down_time + swiglu_time;
        let proj_total = qkv_time + o_proj_time;
        let other = qk_norm_time + rope_time + kv_cache_time + norm_time;

        println!();
        println!("=== Time Distribution (sorted by impact) ===");
        println!(
            "Attention:       {:8.2} ms ({:.1}%)",
            attn_time,
            100.0 * attn_time / avg_total
        );
        println!(
            "FFN total:       {:8.2} ms ({:.1}%)",
            ffn_total,
            100.0 * ffn_total / avg_total
        );
        println!("  - gate+up:     {:8.2} ms", gate_up_time);
        println!("  - down:        {:8.2} ms", down_time);
        println!("  - swiglu:      {:8.2} ms", swiglu_time);
        println!(
            "QKV+O proj:      {:8.2} ms ({:.1}%)",
            proj_total,
            100.0 * proj_total / avg_total
        );
        println!(
            "Other:           {:8.2} ms ({:.1}%)",
            other,
            100.0 * other / avg_total
        );

        println!();
        println!("=== Gap Analysis (vs llama.cpp ~656ms baseline) ===");
        let gap = avg_total - 656.0;
        println!(
            "Total gap:       {:8.2} ms ({:.1}%)",
            gap,
            100.0 * gap / 656.0
        );
        println!("");

        // Per-layer breakdown
        println!("=== Per-Layer Average ===");
        println!(
            "Attention:       {:8.2} us/layer",
            attn_time * 1000.0 / n_layers as f64
        );
        println!(
            "FFN gate+up:     {:8.2} us/layer",
            gate_up_time * 1000.0 / n_layers as f64
        );
        println!(
            "FFN down:        {:8.2} us/layer",
            down_time * 1000.0 / n_layers as f64
        );
        println!(
            "QKV projection:  {:8.2} us/layer",
            qkv_time * 1000.0 / n_layers as f64
        );
    }
}

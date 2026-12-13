// Detailed prefill performance analysis
use infer_train::inference::forward::ForwardExecutor;
use infer_train::inference::simple_model::SimpleModel;
use infer_train::tokenizer::{TokenId, Tokenizer, TokenizerError};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: {} <model.gguf>", args[0]);
        return;
    }

    let model_path = &args[1];
    println!("=== Prefill Performance Analysis ===");
    println!("Model: {}", model_path);

    let tokenizer = SimpleTokenizer {};
    let model = SimpleModel::load(model_path, Box::new(tokenizer))
        .expect("Failed to load model");
    let config = model.config().clone();

    println!("\n=== Model Configuration ===");
    println!("n_layers: {}", config.n_layers);
    println!("hidden_size: {}", config.hidden_size);
    println!("intermediate_size: {}", config.intermediate_size);
    println!("n_heads: {}", config.n_heads);
    println!("n_kv_heads: {}", config.n_kv_heads);
    println!("head_dim: {}", config.head_dim());

    let n_tokens = 512usize;
    println!("\n=== Theoretical Compute ({} tokens) ===", n_tokens);

    let hs = config.hidden_size as f64;
    let is = config.intermediate_size as f64;
    let nl = config.n_layers as f64;
    let nt = n_tokens as f64;

    let qkv_flops = 3.0 * 2.0 * nt * hs * hs;
    let gate_up_flops = 2.0 * 2.0 * nt * hs * is;
    let down_flops = 2.0 * nt * is * hs;
    let total_flops = (qkv_flops + gate_up_flops + down_flops) * nl;

    println!("  Q/K/V projection: {:.2} GFLOPs", qkv_flops / 1e9);
    println!("  Gate/Up proj:     {:.2} GFLOPs", gate_up_flops / 1e9);
    println!("  Down proj:        {:.2} GFLOPs", down_flops / 1e9);
    println!("  All layers:       {:.2} GFLOPs", total_flops / 1e9);

    let mut executor = ForwardExecutor::new(model);
    executor.enable_timing();
    let tokens: Vec<u32> = (0..n_tokens as u32).collect();

    println!("\n=== Running Prefill ===");
    let start = Instant::now();
    let _ = executor.forward_batch(&tokens).expect("Prefill failed");
    let total_time = start.elapsed();

    println!("Total time: {:.2} ms", total_time.as_secs_f64() * 1000.0);
    println!(
        "Throughput: {:.2} t/s",
        n_tokens as f64 / total_time.as_secs_f64()
    );
    println!(
        "Effective GFLOPS: {:.2}",
        total_flops / total_time.as_secs_f64() / 1e9
    );

    if let Some(timing) = executor.timing() {
        timing.print_summary();
    }
}

struct SimpleTokenizer;

impl Tokenizer for SimpleTokenizer {
    fn encode(&self, _text: &str) -> Result<Vec<TokenId>, TokenizerError> {
        Ok(vec![])
    }
    fn decode(&self, _tokens: &[TokenId]) -> Result<String, TokenizerError> {
        Ok(String::new())
    }
    fn decode_skip_special(
        &self,
        _tokens: &[TokenId],
    ) -> Result<String, TokenizerError> {
        Ok(String::new())
    }
    fn vocab_size(&self) -> usize {
        0
    }
    fn id_to_token(&self, _id: TokenId) -> Option<&str> {
        None
    }
    fn token_to_id(&self, _token: &str) -> Option<TokenId> {
        None
    }
    fn bos_token(&self) -> Option<u32> {
        None
    }
    fn eos_token(&self) -> Option<u32> {
        None
    }
    fn unk_token(&self) -> Option<u32> {
        None
    }
    fn pad_token(&self) -> Option<u32> {
        None
    }
}

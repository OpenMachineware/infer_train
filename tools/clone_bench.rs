// Benchmark: Measure clone overhead of LayerWeightNames

use std::time::Instant;

#[derive(Clone)]
struct LayerWeightNames {
    attn_norm: String,
    attn_q: String,
    attn_k: String,
    attn_v: String,
    attn_q_bias: String,
    attn_k_bias: String,
    attn_v_bias: String,
    attn_q_norm: String,
    attn_k_norm: String,
    attn_output: String,
    ffn_norm: String,
    ffn_gate: String,
    ffn_up: String,
    ffn_down: String,
}

impl LayerWeightNames {
    fn new(layer_idx: usize) -> Self {
        Self {
            attn_norm: format!("blk.{}.attn_norm.weight", layer_idx),
            attn_q: format!("blk.{}.attn_q.weight", layer_idx),
            attn_k: format!("blk.{}.attn_k.weight", layer_idx),
            attn_v: format!("blk.{}.attn_v.weight", layer_idx),
            attn_q_bias: format!("blk.{}.attn_q.bias", layer_idx),
            attn_k_bias: format!("blk.{}.attn_k.bias", layer_idx),
            attn_v_bias: format!("blk.{}.attn_v.bias", layer_idx),
            attn_q_norm: format!("blk.{}.attn_q_norm.weight", layer_idx),
            attn_k_norm: format!("blk.{}.attn_k_norm.weight", layer_idx),
            attn_output: format!("blk.{}.attn_output.weight", layer_idx),
            ffn_norm: format!("blk.{}.ffn_norm.weight", layer_idx),
            ffn_gate: format!("blk.{}.ffn_gate.weight", layer_idx),
            ffn_up: format!("blk.{}.ffn_up.weight", layer_idx),
            ffn_down: format!("blk.{}.ffn_down.weight", layer_idx),
        }
    }

    fn total_chars(&self) -> usize {
        self.attn_norm.len() + self.attn_q.len() + self.attn_k.len()
            + self.attn_v.len() + self.attn_q_bias.len() + self.attn_k_bias.len()
            + self.attn_v_bias.len() + self.attn_q_norm.len() + self.attn_k_norm.len()
            + self.attn_output.len() + self.ffn_norm.len() + self.ffn_gate.len()
            + self.ffn_up.len() + self.ffn_down.len()
    }
}

fn main() {
    let layers: Vec<LayerWeightNames> = (0..32).map(|i| LayerWeightNames::new(i)).collect();

    // Measure clone overhead
    let total_chars: usize = layers.iter().map(|l| l.total_chars()).sum();
    println!("Total chars in all layer names: {} chars = {} bytes", total_chars, total_chars);
    println!("Avg chars per layer: {} chars", total_chars / 32);

    let reps = 100_000;

    // Warmup
    for _ in 0..1000 {
        let _ = layers[0].clone();
    }

    // Benchmark clone
    let start = Instant::now();
    let mut total_len = 0usize;
    for _ in 0..reps {
        let cloned = layers[0].clone();
        total_len += cloned.attn_q.len(); // prevent optimization
    }
    let elapsed = start.elapsed().as_nanos();

    println!("\nClone benchmark ({} reps):", reps);
    println!("  Total time: {} us", elapsed / 1000);
    println!("  Per clone: {} ns", elapsed / reps as u128);
    println!("  Throughput: {:.2} clones/ms", reps as f64 / (elapsed as f64 / 1_000_000.0));

    // Simulate real workload: 32 layers * 128 tokens
    let n_tokens = 128;
    let n_layers = 32;
    let total_calls = n_tokens * n_layers;

    let start = Instant::now();
    for _ in 0..n_tokens {
        for layer_idx in 0..n_layers {
            let _cloned = layers[layer_idx].clone();
        }
    }
    let elapsed = start.elapsed().as_nanos();

    println!("\nSimulated workload ({} tokens x {} layers):", n_tokens, n_layers);
    println!("  Total time: {} us", elapsed / 1000);
    println!("  Per layer: {} ns", elapsed / total_calls as u128);
    println!("  Total clones: {}", total_calls);

    // Prevent optimization
    if total_len > 1_000_000 {
        println!("{}", total_len);
    }
}

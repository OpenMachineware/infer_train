//! Test Flash Attention performance: F16 direct vs F32 with simd_gemm
use infer_train::backend::arm::flash_attn::{
    flash_attn_multihead_causal_tiled_f16, flash_attn_multihead_q_tiled,
};
use std::time::Instant;

fn main() {
    // Qwen3-0.6B dimensions
    let n_heads = 16;
    let n_kv_heads = 8;
    let head_dim = 128;
    let n_q = 512;
    let kv_offset = 0;

    println!("=== Flash Attention Performance Comparison ===");
    println!(
        "n_q: {}, n_heads: {}, n_kv_heads: {}, head_dim: {}",
        n_q, n_heads, n_kv_heads, head_dim
    );

    // Create test data
    let q_batch: Vec<f32> = vec![0.5; n_q * n_heads * head_dim];
    let kv_len = kv_offset + n_q;
    let k_cache_f16: Vec<half::f16> =
        vec![half::f16::from_f32(0.5); n_kv_heads * kv_len * head_dim];
    let v_cache_f16: Vec<half::f16> =
        vec![half::f16::from_f32(0.5); n_kv_heads * kv_len * head_dim];

    let scale = 1.0 / (head_dim as f32).sqrt();

    // Convert F16 to F32 for comparison
    let k_cache_f32: Vec<f32> =
        k_cache_f16.iter().map(|f| f.to_f32()).collect();
    let v_cache_f32: Vec<f32> =
        v_cache_f16.iter().map(|f| f.to_f32()).collect();

    let mut output_f16: Vec<f32> = vec![0.0; n_q * n_heads * head_dim];
    let mut output_f32: Vec<f32> = vec![0.0; n_q * n_heads * head_dim];

    // Warmup
    for _ in 0..2 {
        flash_attn_multihead_causal_tiled_f16(
            &q_batch,
            &k_cache_f16,
            &v_cache_f16,
            &mut output_f16,
            n_q,
            n_heads,
            n_kv_heads,
            head_dim,
            kv_offset,
            scale,
        );
        flash_attn_multihead_q_tiled(
            &q_batch,
            &k_cache_f32,
            &v_cache_f32,
            &mut output_f32,
            n_q,
            n_heads,
            n_kv_heads,
            head_dim,
            kv_offset,
            scale,
        );
    }

    // Benchmark F16 direct
    let iterations = 5;
    let start = Instant::now();
    for _ in 0..iterations {
        flash_attn_multihead_causal_tiled_f16(
            &q_batch,
            &k_cache_f16,
            &v_cache_f16,
            &mut output_f16,
            n_q,
            n_heads,
            n_kv_heads,
            head_dim,
            kv_offset,
            scale,
        );
    }
    let f16_ms = start.elapsed().as_millis() as f64 / iterations as f64;

    // Benchmark F32 with simd_gemm
    let start = Instant::now();
    for _ in 0..iterations {
        // Simulate the conversion overhead
        let k_f32: Vec<f32> = k_cache_f16.iter().map(|f| f.to_f32()).collect();
        let v_f32: Vec<f32> = v_cache_f16.iter().map(|f| f.to_f32()).collect();
        flash_attn_multihead_q_tiled(
            &q_batch,
            &k_f32,
            &v_f32,
            &mut output_f32,
            n_q,
            n_heads,
            n_kv_heads,
            head_dim,
            kv_offset,
            scale,
        );
    }
    let f32_convert_ms = start.elapsed().as_millis() as f64 / iterations as f64;

    // Benchmark F32 without conversion (already converted)
    let start = Instant::now();
    for _ in 0..iterations {
        flash_attn_multihead_q_tiled(
            &q_batch,
            &k_cache_f32,
            &v_cache_f32,
            &mut output_f32,
            n_q,
            n_heads,
            n_kv_heads,
            head_dim,
            kv_offset,
            scale,
        );
    }
    let f32_ms = start.elapsed().as_millis() as f64 / iterations as f64;

    // Check correctness
    let correct = output_f16
        .iter()
        .zip(output_f32.iter())
        .all(|(a, b)| (a - b).abs() < 0.01);

    println!("\n--- Results ---");
    println!("F16 direct (element-by-element):  {:.2} ms", f16_ms);
    println!("F32 + simd_gemm (with convert):   {:.2} ms", f32_convert_ms);
    println!("F32 + simd_gemm (no convert):     {:.2} ms", f32_ms);
    println!("\nF16 first element: {}", output_f16[0]);
    println!("F32 first element: {}", output_f32[0]);
    println!("Correct: {}", correct);
}

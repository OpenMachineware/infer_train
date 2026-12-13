// Measure actual prefill GEMM overhead vs pure compute
use clap::Parser;
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::gemm::{GemmOp, gemm_graph_work_fn};
#[cfg(target_arch = "aarch64")]
use infer_train::backend::thread_pool::{GraphExecutor, GraphOp};
#[cfg(target_arch = "aarch64")]
use infer_train::inference::SimpleModel;
#[cfg(target_arch = "aarch64")]
use infer_train::model::GGUFFile;
#[cfg(target_arch = "aarch64")]
use infer_train::tokenizer::create_tokenizer;
#[cfg(target_arch = "aarch64")]
use infer_train::types::{BlockQ8_K, QK_K, QuantType};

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

    let config = model.config();
    let hidden_size = config.hidden_size;
    let intermediate_size = config.intermediate_size;
    let n_tokens = 512;
    let n_threads = 8;

    println!("=== Prefill GEMM Overhead Analysis ===");
    println!("hidden_size: {}", hidden_size);
    println!("intermediate_size: {}", intermediate_size);
    println!("n_tokens: {}", n_tokens);
    println!("n_threads: {}", n_threads);

    // Create fake quantized input
    let nb = hidden_size / QK_K;
    let input: Vec<BlockQ8_K> = (0..n_tokens * nb)
        .map(|i| BlockQ8_K {
            d: 1.0,
            qs: core::array::from_fn(|j| ((i * 17 + j * 3 + 5) % 256) as i8),
            bsums: core::array::from_fn(|j| ((i + j) % 100) as i16),
        })
        .collect();

    // Create output buffers
    let mut gate_output = vec![0.0f32; n_tokens * intermediate_size];
    let mut up_output = vec![0.0f32; n_tokens * intermediate_size];

    let executor = GraphExecutor::new(n_threads);

    // Measure GEMM overhead for one layer
    let iterations = 10;
    let mut total_get_tensor_us = 0u64;
    let mut total_create_op_us = 0u64;
    let mut total_execute_us = 0u64;

    for layer in 0..28.min(1) {
        let gate_name = format!("blk.{}.ffn_gate.weight", layer);
        let up_name = format!("blk.{}.ffn_up.weight", layer);

        for _ in 0..iterations {
            // Step 1: Get tensor metadata and data (like linear_gemm_batch_graph does)
            let t1 = Instant::now();
            let gate_meta = model.get_tensor_meta(&gate_name).unwrap();
            let gate_data = model.get_tensor(&gate_name).unwrap();
            let up_meta = model.get_tensor_meta(&up_name).unwrap();
            let up_data = model.get_tensor(&up_name).unwrap();
            total_get_tensor_us += t1.elapsed().as_micros() as u64;

            // Step 2: Create GemmOps (like linear_gemm_batch_graph does)
            let t2 = Instant::now();
            let gate_stride =
                gate_meta.strides.get(1).copied().unwrap_or(0) as usize;
            let up_stride =
                up_meta.strides.get(1).copied().unwrap_or(0) as usize;

            let gate_op = GemmOp::new(
                gate_data,
                gate_stride,
                &input,
                &mut gate_output,
                intermediate_size,
                hidden_size,
                n_tokens,
                gate_meta.quant_type,
            );
            let up_op = GemmOp::new(
                up_data,
                up_stride,
                &input,
                &mut up_output,
                intermediate_size,
                hidden_size,
                n_tokens,
                up_meta.quant_type,
            );
            let gemm_ops = vec![gate_op, up_op];
            total_create_op_us += t2.elapsed().as_micros() as u64;

            // Step 3: Execute
            let t3 = Instant::now();
            let total_chunks: usize =
                gemm_ops.iter().map(|op| op.n_chunks()).sum();
            let graph_op = GraphOp::new(
                total_chunks,
                gemm_graph_work_fn,
                &gemm_ops as *const _ as *const u8,
            );
            unsafe {
                executor.execute(&[graph_op]);
            }
            std::mem::forget(gemm_ops);
            total_execute_us += t3.elapsed().as_micros() as u64;
        }
    }

    println!("\nPer-layer breakdown ({} iterations):", iterations);
    println!(
        "  Get tensor data: {:.2} us",
        total_get_tensor_us as f64 / iterations as f64
    );
    println!(
        "  Create GemmOps: {:.2} us",
        total_create_op_us as f64 / iterations as f64
    );
    println!(
        "  Execute: {:.2} ms",
        total_execute_us as f64 / iterations as f64 / 1000.0
    );
    println!(
        "  Total: {:.2} ms",
        (total_get_tensor_us + total_create_op_us + total_execute_us) as f64
            / iterations as f64
            / 1000.0
    );

    let total_flops = 2.0
        * intermediate_size as f64
        * hidden_size as f64
        * n_tokens as f64
        * 2.0;
    let gflops =
        total_flops / (total_execute_us as f64 / iterations as f64 * 1000.0);
    println!("\nThroughput: {:.2} GFLOPS", gflops);
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

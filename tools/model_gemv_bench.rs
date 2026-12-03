// Benchmark GEMV with actual model weights
use clap::Parser;
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use infer_train::backend::arm::gemv::gemv_q5_k_transposed;
#[cfg(target_arch = "aarch64")]
use infer_train::inference::SimpleModel;
#[cfg(target_arch = "aarch64")]
use infer_train::model::GgufFile;
#[cfg(target_arch = "aarch64")]
use infer_train::tokenizer::create_tokenizer;
#[cfg(target_arch = "aarch64")]
use infer_train::types::BlockQ8_K;

#[derive(Parser)]
struct Args {
    #[arg(short, long)]
    model: String,
    #[arg(short, long, default_value = "100")]
    reps: usize,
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

    println!("=== Model GEMV Benchmark ===");
    println!("Model: {}", args.model);
    println!("Threads: {}", args.threads);
    println!("Reps: {}", args.reps);
    println!();

    // Test ffn_down for layer 0
    let weight_name = "blk.0.ffn_down.weight";
    let tensor = model.get_tensor_meta(weight_name).expect("Tensor not found");
    let weight_data =
        model.get_tensor(weight_name).expect("Weight data not found");
    let stride = tensor.strides.get(1).copied().unwrap_or(0) as usize;

    println!("ffn_down weight:");
    println!("  dims: {:?}", tensor.dims);
    println!("  strides: {:?}", tensor.strides);
    println!("  quant_type: {:?}", tensor.quant_type);
    println!("  stride: {}", stride);

    // Create synthetic Q8_K input (8960 / 256 = 35 blocks)
    let nb = 35;
    let mut input: Vec<BlockQ8_K> = Vec::with_capacity(nb);
    for i in 0..nb {
        let mut qs = [0i8; 256];
        for j in 0..256 {
            qs[j] = ((i + j) % 127) as i8;
        }
        input.push(BlockQ8_K { d: 0.3, qs, bsums: [0i16; 16] });
    }

    // Output buffer (1536 rows)
    let mut output = vec![0.0f32; 1536];

    // Warmup
    for _ in 0..5 {
        unsafe {
            gemv_q5_k_transposed(
                weight_data,
                stride,
                &input,
                &mut output,
                1536,
                8960,
                args.threads,
            );
        }
    }

    // Benchmark
    let start = Instant::now();
    for _ in 0..args.reps {
        unsafe {
            gemv_q5_k_transposed(
                weight_data,
                stride,
                &input,
                &mut output,
                1536,
                8960,
                args.threads,
            );
        }
    }
    let time_ms = start.elapsed().as_secs_f64() / args.reps as f64 * 1000.0;

    println!("\nffn_down GEMV: {:.2} ms ({:.0} us)", time_ms, time_ms * 1000.0);

    // Compare with stride=0
    let start = Instant::now();
    for _ in 0..args.reps {
        unsafe {
            gemv_q5_k_transposed(
                weight_data,
                0, // stride=0
                &input,
                &mut output,
                1536,
                8960,
                args.threads,
            );
        }
    }
    let time_ms_no_stride =
        start.elapsed().as_secs_f64() / args.reps as f64 * 1000.0;

    println!(
        "ffn_down GEMV (stride=0): {:.2} ms ({:.0} us)",
        time_ms_no_stride,
        time_ms_no_stride * 1000.0
    );

    // Prevent optimization
    if output[0] > 1e30 {
        println!("{:?}", output);
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("This benchmark only runs on aarch64");
}

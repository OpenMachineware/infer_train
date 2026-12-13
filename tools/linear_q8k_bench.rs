// Benchmark linear_q8_k overhead
use infer_train::backend::arm::linear::linear_q8_k;
use infer_train::inference::SimpleModel;
use infer_train::model::GGUFFile;
use infer_train::tokenizer::create_tokenizer;
use infer_train::types::BlockQ8_K;
use std::time::Instant;

fn main() {
    let model_path = "DeepSeek-R1-Distill-Qwen-1.5B-Q5_K_M.gguf";
    let gguf = GGUFFile::load(model_path).expect("Failed to load GGUF");
    let meta =
        gguf.tokenizer_metadata().expect("Failed to get tokenizer metadata");
    let tokenizer = create_tokenizer(meta).expect("Failed to create tokenizer");
    let model =
        SimpleModel::load(model_path, tokenizer).expect("Failed to load model");

    let weight_name = "blk.0.ffn_down.weight";
    let tensor = model.get_tensor_meta(weight_name).unwrap();
    let weight_data = model.get_tensor(weight_name).unwrap();
    let stride = tensor.strides.get(1).copied().unwrap_or(0) as usize;

    // Create input (35 blocks = 8960 / 256)
    let nb = 35;
    let mut input: Vec<BlockQ8_K> = Vec::with_capacity(nb);
    for i in 0..nb {
        let mut qs = [0i8; 256];
        for j in 0..256 {
            qs[j] = ((i + j) % 127) as i8;
        }
        input.push(BlockQ8_K { d: 0.3, qs, bsums: [0i16; 16] });
    }

    let mut output = vec![0.0f32; 1536];
    let reps = 200;

    // Warmup
    for _ in 0..5 {
        linear_q8_k(
            &input,
            8960,
            weight_data,
            tensor.quant_type,
            stride,
            &mut output,
            8,
        )
        .unwrap();
    }

    // Benchmark linear_q8_k
    let start = Instant::now();
    for _ in 0..reps {
        linear_q8_k(
            &input,
            8960,
            weight_data,
            tensor.quant_type,
            stride,
            &mut output,
            8,
        )
        .unwrap();
    }
    let time = start.elapsed().as_secs_f64() / reps as f64 * 1e6;
    println!("linear_q8_k: {:.2} us", time);

    // Benchmark direct GEMV call
    use infer_train::backend::arm::gemv::gemv_q6_k_transposed;
    let start = Instant::now();
    for _ in 0..reps {
        unsafe {
            gemv_q6_k_transposed(
                weight_data,
                stride,
                &input,
                &mut output,
                1536,
                8960,
                8,
            );
        }
    }
    let time_direct = start.elapsed().as_secs_f64() / reps as f64 * 1e6;
    println!("Direct GEMV: {:.2} us", time_direct);

    println!("Overhead: {:.2} us", time - time_direct);
}

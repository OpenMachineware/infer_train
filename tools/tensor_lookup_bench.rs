// Benchmark tensor lookup overhead
use infer_train::inference::SimpleModel;
use infer_train::model::GGUFFile;
use infer_train::tokenizer::create_tokenizer;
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
    let reps = 10000;

    // Test get_tensor_meta
    let start = Instant::now();
    for _ in 0..reps {
        let tensor = model.get_tensor_meta(weight_name);
        std::hint::black_box(tensor);
    }
    let time_meta = start.elapsed().as_secs_f64() / reps as f64 * 1e6;
    println!("get_tensor_meta: {:.2} us", time_meta);

    // Test get_tensor
    let start = Instant::now();
    for _ in 0..reps {
        let data = model.get_tensor(weight_name);
        std::hint::black_box(data);
    }
    let time_data = start.elapsed().as_secs_f64() / reps as f64 * 1e6;
    println!("get_tensor: {:.2} us", time_data);

    // Test combined
    let start = Instant::now();
    for _ in 0..reps {
        let tensor = model.get_tensor_meta(weight_name).unwrap();
        let data = model.get_tensor(weight_name);
        let stride = tensor.strides.get(1).copied().unwrap_or(0);
        std::hint::black_box((tensor, data, stride));
    }
    let time_combined = start.elapsed().as_secs_f64() / reps as f64 * 1e6;
    println!("Combined lookup: {:.2} us", time_combined);
}

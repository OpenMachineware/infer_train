use infer_train::model::GGUFFile;
use infer_train::inference::SimpleModel;
use infer_train::tokenizer::create_tokenizer;

fn main() {
    let gguf = GGUFFile::load("DeepSeek-R1-Distill-Qwen-1.5B-Q5_K_M.gguf").expect("Failed to load");
    let meta = gguf.tokenizer_metadata().expect("Failed to get meta");
    let tokenizer = create_tokenizer(meta).expect("Failed to create tokenizer");
    let model = SimpleModel::load("DeepSeek-R1-Distill-Qwen-1.5B-Q5_K_M.gguf", tokenizer).expect("Failed to load model");

    // Check stride for FFN weights
    for layer in 0..3 {
        for name in &["ffn_gate", "ffn_up", "ffn_down"] {
            let full_name = format!("blk.{}.{}.weight", layer, name);
            if let Some(tensor) = model.get_tensor_meta(&full_name) {
                println!("{}: dims={:?}, strides={:?}, quant_type={:?}",
                    full_name, tensor.dims, tensor.strides, tensor.quant_type);
            }
        }
    }
}

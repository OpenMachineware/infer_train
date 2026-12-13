// Print model configuration
use infer_train::inference::SimpleModel;
use infer_train::model::GGUFFile;
use infer_train::tokenizer::create_tokenizer;

fn main() {
    let model_path =
        std::env::args().nth(1).expect("Usage: print_config <model.gguf>");

    let gguf = GGUFFile::load(&model_path).expect("Failed to load GGUF");
    let meta =
        gguf.tokenizer_metadata().expect("Failed to get tokenizer metadata");
    let tokenizer = create_tokenizer(meta).expect("Failed to create tokenizer");
    let model = SimpleModel::load(&model_path, tokenizer)
        .expect("Failed to load model");

    let config = model.config();

    println!("=== Model Configuration ===");
    println!("n_layers: {}", config.n_layers);
    println!("hidden_size: {}", config.hidden_size);
    println!("intermediate_size: {}", config.intermediate_size);
    println!("n_heads: {}", config.n_heads);
    println!("n_kv_heads: {}", config.n_kv_heads);
    println!("head_dim: {}", config.head_dim);
    println!("vocab_size: {}", config.vocab_size);
    println!("context_length: {}", config.context_length);
}

use infer_train::model::GGUFFile;

fn main() {
    let path = std::env::args().nth(1).expect("Model path");
    let gguf = GGUFFile::load(&path).expect("Failed to load");

    // Check config
    if let Some(hs) = gguf.kv.get("qwen3.embedding_length") {
        println!("hidden_size: {:?}", hs);
    }
    if let Some(is) = gguf.kv.get("qwen3.feed_forward_length") {
        println!("intermediate_size: {:?}", is);
    }

    // Check tensor dimensions
    for name in
        ["token_embd.weight", "blk.0.attn_q.weight", "blk.0.ffn_gate.weight"]
    {
        if let Some(meta) = gguf.tensors.iter().find(|t| t.name == name) {
            println!("{}: {:?}", name, meta);
        }
    }
}

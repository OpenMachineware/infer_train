use infer_train::model::GGUFFile;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: list_tensors <model.gguf>");
        std::process::exit(1);
    }

    let gguf = GGUFFile::load(&args[1]).expect("Failed to load GGUF");

    // Find tensor names matching ffn or attn patterns
    let mut ffn_tensors: Vec<_> = gguf.tensors.iter()
        .filter(|t| t.name.contains("ffn") || t.name.contains("attn"))
        .collect();
    ffn_tensors.sort_by(|a, b| a.name.cmp(&b.name));

    for t in ffn_tensors.iter().take(30) {
        println!("{}: {:?} {:?}", t.name, t.dims, t.quant_type);
    }
}

use infer_train::model::GgufFile;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: check_quant_type <model.gguf>");
        std::process::exit(1);
    }

    let gguf = GgufFile::load(&args[1]).expect("Failed to load GGUF");

    // Find layer 0 weights
    for t in &gguf.tensors {
        if t.name.contains("blk.0")
            && (t.name.contains("gate")
                || t.name.contains("up")
                || t.name.contains("q.")
                || t.name.contains("down"))
        {
            println!("{}: {:?}", t.name, t.quant_type);
        }
    }
}

use infer_train::inference::SimpleModel;
use infer_train::model::GGUFFile;
use infer_train::tokenizer::create_tokenizer;
use infer_train::types::QK_K;

fn main() {
    let model_path = "./DeepSeek-R1-Distill-Qwen-1.5B-Q5_K_M.gguf";

    let gguf = GGUFFile::load(model_path).expect("Failed to load model");
    let tokenizer = create_tokenizer(
        gguf.tokenizer_metadata().expect("Failed to get metadata"),
    )
    .expect("Failed to create tokenizer");
    let model =
        SimpleModel::load(model_path, tokenizer).expect("Failed to load model");

    // Check FFN dimensions
    let hidden = 1536;
    let intermediate = 8960;

    // Gate: input = hidden, output = intermediate
    // So for GEMV, out_features = intermediate = 8960
    println!("Gate/Up GEMV:");
    println!("  Input (K dimension): {}", hidden);
    println!("  Output (M dimension): {}", intermediate);
    println!("  out_features (output.len()) = {}", intermediate);
    println!("  Should use multi-thread? {} >= 2048? YES", intermediate);

    // Down: input = intermediate, output = hidden
    println!("\nDown GEMV:");
    println!("  Input (K dimension): {}", intermediate);
    println!("  Output (M dimension): {}", hidden);
    println!("  out_features (output.len()) = {}", hidden);
    println!("  Should use multi-thread? {} >= 2048? NO", hidden);

    // Check weight layout
    println!("\nWeight layout (transposed):");
    println!("  Gate: [1536, 8960] means 1536 rows of 8960 elements each");
    println!(
        "  But for GEMV with n=1, we compute output[i] = sum(weight_row[i] * input)"
    );
    println!("  So out_features = number of weight rows = 1536");
    println!("\n  WAIT! This is the issue!");
    println!(
        "  The weight tensor is [in_features, out_features] = [1536, 8960]"
    );
    println!("  For transposed GEMV, weight_rows = out_features = 8960");
    println!("  But we're computing output.len() = 8960 correctly!");
    println!("\n  Let me check the actual GEMV call...");

    // The actual check
    println!("\nActual thresholds:");
    println!(
        "  Gate/Up: out_features = 8960, threshold = 2048, use_threads = true"
    );
    println!(
        "  Down: out_features = 1536, threshold = 2048, use_threads = false"
    );
}

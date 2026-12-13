// Check GEMM path selection for different models
use infer_train::backend::arm::gemm_dispatch::{select_gemm_kernel, InputType, GemmKernel};
use infer_train::types::QuantType;

fn main() {
    println!("=== GEMM Path Selection ===\n");

    // 0.6B gate_up_proj: Q4_K
    let kernel_06b = select_gemm_kernel(
        QuantType::Q4_K,
        InputType::Q8_K,
        3072,   // out_features
        1024,   // in_features
        512,    // n_tokens
        8,
    );
    println!("0.6B gate_up_proj (Q4_K, 3072x1024x512): {:?}", kernel_06b);

    // 1.5B gate_up_proj: Q5_K
    let kernel_15b = select_gemm_kernel(
        QuantType::Q5_K,
        InputType::Q8_K,
        8960,   // out_features
        1536,   // in_features
        512,    // n_tokens
        8,
    );
    println!("1.5B gate_up_proj (Q5_K, 8960x1536x512): {:?}", kernel_15b);

    // 0.6B down_proj: Q4_K
    let kernel_06b_down = select_gemm_kernel(
        QuantType::Q4_K,
        InputType::Q8_K,
        1024,   // out_features
        3072,   // in_features
        512,    // n_tokens
        8,
    );
    println!("0.6B down_proj (Q4_K, 1024x3072x512): {:?}", kernel_06b_down);

    // 1.5B down_proj: Q5_K
    let kernel_15b_down = select_gemm_kernel(
        QuantType::Q5_K,
        InputType::Q8_K,
        1536,   // out_features
        8960,   // in_features
        512,    // n_tokens
        8,
    );
    println!("1.5B down_proj (Q5_K, 1536x8960x512): {:?}", kernel_15b_down);

    // Check dimension alignment
    println!("\n=== Dimension Alignment ===");
    println!("0.6B gate_up: out_features=3072, 3072 % 8 = {}", 3072 % 8);
    println!("1.5B gate_up: out_features=8960, 8960 % 8 = {}", 8960 % 8);
    println!("0.6B down: out_features=1024, 1024 % 8 = {}", 1024 % 8);
    println!("1.5B down: out_features=1536, 1536 % 8 = {}", 1536 % 8);

    // Check if n_tokens meets requirement
    println!("\nn_tokens=512, 512 % 4 = {}", 512 % 4);
}

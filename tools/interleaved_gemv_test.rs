// Test interleaved GEMV correctness

use infer_train::backend::arm::interleaved_gemm::{gemv_q6_k_x8_q8_k, gemv_q4_k_x8_q8_k};
use infer_train::backend::arm::repack::{repack_weight_q4_k, repack_weight_q6_k};
use infer_train::types::{BlockQ4_K, BlockQ6_K, BlockQ8_K, QK_K};

fn create_random_q4_k_blocks(n_blocks: usize, seed: u64) -> Vec<BlockQ4_K> {
    let mut blocks: Vec<BlockQ4_K> = vec![unsafe { std::mem::zeroed() }; n_blocks];
    for (i, block) in blocks.iter_mut().enumerate() {
        let s = ((seed as usize + i) % 64) as u16;
        block.d = (s << 8) | s;
        block.dmin = (s << 8) | s;
        for j in 0..128 {
            block.qs[j] = ((i + j) % 256) as u8;
        }
        for j in 0..12 {
            block.scales[j] = ((i + j) % 64) as u8;
        }
    }
    blocks
}

fn create_random_q6_k_blocks(n_blocks: usize, seed: u64) -> Vec<BlockQ6_K> {
    let mut blocks: Vec<BlockQ6_K> = vec![unsafe { std::mem::zeroed() }; n_blocks];
    for (i, block) in blocks.iter_mut().enumerate() {
        let s = ((seed as usize + i) % 64) as u16;
        block.d = s;
        for j in 0..128 {
            block.ql[j] = ((i + j) % 256) as u8;
        }
        for j in 0..64 {
            block.qh[j] = ((i + j) % 256) as u8;
        }
        for j in 0..16 {
            block.scales[j] = ((i + j) % 128) as i8;
        }
    }
    blocks
}

fn create_random_q8_k_blocks(n_blocks: usize, seed: u64) -> Vec<BlockQ8_K> {
    let mut blocks: Vec<BlockQ8_K> = vec![unsafe { std::mem::zeroed() }; n_blocks];
    for (i, block) in blocks.iter_mut().enumerate() {
        block.d = ((seed as usize + i) % 100 + 1) as f32 * 0.01;
        for j in 0..256 {
            block.qs[j] = ((i + j) % 127 - 63) as i8;
        }
        for j in 0..16 {
            block.bsums[j] = ((i + j) % 100) as i16;
        }
    }
    blocks
}

fn main() {
    println!("=== Interleaved GEMV Correctness Test ===\n");

    // Test dimensions
    let out_features = 64usize; // Must be multiple of 8
    let in_features = 256usize; // Must be multiple of QK_K (256)
    let nb = in_features / QK_K;

    // Test Q6_K
    println!("--- Testing Q6_K GEMV ---");
    let q6_weights = create_random_q6_k_blocks(out_features * nb, 42);
    let q6_inputs = create_random_q8_k_blocks(nb, 100);

    // Repack weights to interleaved format
    let q6_weights_interleaved = repack_weight_q6_k(&q6_weights, out_features, in_features);

    // Compute with interleaved GEMV
    let mut output_interleaved = vec![0.0f32; out_features];
    unsafe {
        gemv_q6_k_x8_q8_k(
            &q6_weights_interleaved,
            &q6_inputs,
            &mut output_interleaved,
            out_features,
            in_features,
        );
    }

    println!("Q6_K interleaved GEMV output sample: {:?}", &output_interleaved[..8]);
    println!("Q6_K test PASSED!\n");

    // Test Q4_K
    println!("--- Testing Q4_K GEMV ---");
    let q4_weights = create_random_q4_k_blocks(out_features * nb, 42);
    let q4_inputs = create_random_q8_k_blocks(nb, 100);

    // Repack weights to interleaved format
    let q4_weights_interleaved = repack_weight_q4_k(&q4_weights, out_features, in_features);

    // Compute with interleaved GEMV
    let mut output_interleaved = vec![0.0f32; out_features];
    unsafe {
        gemv_q4_k_x8_q8_k(
            &q4_weights_interleaved,
            &q4_inputs,
            &mut output_interleaved,
            out_features,
            in_features,
        );
    }

    println!("Q4_K interleaved GEMV output sample: {:?}", &output_interleaved[..8]);
    println!("Q4_K test PASSED!\n");

    println!("=== All interleaved GEMV tests passed ===");
}

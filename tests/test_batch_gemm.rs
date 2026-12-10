// Test batch GEMM scheduling (reference-style architecture)
// This test verifies that the unified task scheduling works correctly

use infer_train::backend::arm::interleaved_gemm::{
    ChunkSchedule, GemmQ4KParams, GemmQ5KParams, GemmQ6KParams, GemmType,
    InterleavedGemmTask, batch_gemm_interleaved, compute_chunk_schedule,
    execute_gemm_chunk,
};
use infer_train::backend::arm::repack::{
    repack_input_q8_k, repack_weight_q4_k, repack_weight_q5_k,
    repack_weight_q6_k,
};
use infer_train::backend::arm::vec_dot::{
    vec_dot_q4_k_q8_k, vec_dot_q5_k_q8_k, vec_dot_q6_k_q8_k,
};
use infer_train::types::{BlockQ4_K, BlockQ5_K, BlockQ6_K, BlockQ8_K, QK_K};

fn fill_q4_k_random(block: &mut BlockQ4_K, seed: u32) {
    let mut rng = seed;
    let next = |rng: &mut u32| {
        *rng = rng.wrapping_mul(1103515245).wrapping_add(12345);
        (*rng >> 16) as u8
    };

    // Set scale and min (f16)
    block.d =
        half::f16::to_bits(half::f16::from_f32(0.5 + (seed % 10) as f32 * 0.1));
    block.dmin =
        half::f16::to_bits(half::f16::from_f32(0.1 + (seed % 5) as f32 * 0.05));

    // Generate 8 subblocks' scales and mins (each 6-bit, 0-63)
    let mut scales = [0u8; 8];
    let mut mins = [0u8; 8];
    for i in 0..8 {
        scales[i] = next(&mut rng) % 64;
        mins[i] = next(&mut rng) % 64;
    }

    // Encode scales and mins into 12 bytes
    for i in 0..12 {
        block.scales[i] = 0;
    }

    for j in 0..4 {
        block.scales[j] = scales[j] & 0x3F;
        block.scales[j + 4] = mins[j] & 0x3F;
    }

    for j in 4..8 {
        block.scales[j + 4] = (scales[j] & 0x0F) | ((mins[j] & 0x0F) << 4);
        block.scales[j - 4] |= (scales[j] >> 4) << 6;
        block.scales[j] |= (mins[j] >> 4) << 6;
    }

    // Fill qs (128 bytes)
    for i in 0..128 {
        block.qs[i] = next(&mut rng);
    }
}

fn fill_q8_k_random(block: &mut BlockQ8_K, seed: u32) {
    let mut rng = seed;
    let next_i8 = |rng: &mut u32| {
        *rng = rng.wrapping_mul(1103515245).wrapping_add(12345);
        ((*rng >> 16) as i8) % 64
    };

    block.d = 0.3 + (seed % 5) as f32 * 0.1;

    // Fill qs (256 bytes)
    for i in 0..256 {
        block.qs[i] = next_i8(&mut rng);
    }

    // Compute bsums
    for g in 0..16 {
        let mut sum: i16 = 0;
        for i in 0..16 {
            sum += block.qs[g * 16 + i] as i16;
        }
        block.bsums[g] = sum;
    }
}

#[test]
fn test_compute_chunk_schedule() {
    // Test that chunk schedule is computed correctly
    let schedule = compute_chunk_schedule(64, 16, 4);
    // 64/8 = 8 row groups, 16/4 = 4 token groups
    assert!(schedule.nr0 == 8);
    assert!(schedule.nr1 == 4);
    assert!(schedule.n_chunks >= 1);

    // Larger case
    let schedule2 = compute_chunk_schedule(1024, 128, 8);
    assert!(schedule2.nr0 == 128);
    assert!(schedule2.nr1 == 32);
    // Should have enough chunks for work-stealing
    assert!(schedule2.n_chunks >= 8 * 4);
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_execute_single_task() {
    // Create a simple Q4_K GEMM task and execute it
    let in_features = QK_K * 4; // 4 K-blocks
    let out_features = 16;
    let n_tokens = 4;
    let n_threads = 2;

    // Create random weights
    let mut weights_q4_k: Vec<BlockQ4_K> = Vec::with_capacity(out_features * 4);
    for i in 0..(out_features * 4) {
        let mut block: BlockQ4_K = unsafe { std::mem::zeroed() };
        fill_q4_k_random(&mut block, i as u32);
        weights_q4_k.push(block);
    }

    // Repack to interleaved format
    let weights_interleaved =
        repack_weight_q4_k(&weights_q4_k, out_features, in_features);

    // Create random inputs
    let mut inputs_q8_k: Vec<BlockQ8_K> = Vec::with_capacity(n_tokens * 4);
    for i in 0..(n_tokens * 4) {
        let mut block: BlockQ8_K = unsafe { std::mem::zeroed() };
        fill_q8_k_random(&mut block, i as u32 + 1000);
        inputs_q8_k.push(block);
    }

    // Repack inputs to interleaved format
    let inputs_interleaved =
        repack_input_q8_k(&inputs_q8_k, n_tokens, in_features);

    // Create output buffer
    let mut output: Vec<f32> = vec![0.0; n_tokens * out_features];

    // Create task with chunk schedule
    let nb = in_features / QK_K;
    let schedule = compute_chunk_schedule(out_features, n_tokens, n_threads);

    let task = InterleavedGemmTask {
        gemm_type: GemmType::Q4K,
        weight_ptr: weights_interleaved.as_ptr() as *const u8,
        input_ptr: inputs_interleaved.as_ptr(),
        output_ptr: output.as_mut_ptr(),
        nb,
        out_features,
        n_tokens,
        schedule,
    };

    // Execute all chunks
    unsafe {
        // Create a workspace
        let mut workspace =
            infer_train::backend::arm::interleaved_gemm::GemmWorkspace::new();
        for chunk_idx in 0..schedule.n_chunks {
            infer_train::backend::arm::interleaved_gemm::execute_gemm_chunk_with_workspace(
                chunk_idx,
                &task,
                &mut workspace,
            );
        }
    }

    // Verify output is non-zero
    let sum: f32 = output.iter().sum();
    assert!(sum != 0.0, "Output should not be all zeros");
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_batch_gemm_q4_k() {
    // Test batch GEMM scheduling with Q4_K
    let in_features = QK_K * 4;
    let out_features = 16;
    let n_tokens = 4;
    let n_threads = 2;

    // Create random weights
    let mut weights_q4_k: Vec<BlockQ4_K> = Vec::with_capacity(out_features * 4);
    for i in 0..(out_features * 4) {
        let mut block: BlockQ4_K = unsafe { std::mem::zeroed() };
        fill_q4_k_random(&mut block, i as u32);
        weights_q4_k.push(block);
    }

    let weights_interleaved =
        repack_weight_q4_k(&weights_q4_k, out_features, in_features);

    // Create random inputs
    let mut inputs_q8_k: Vec<BlockQ8_K> = Vec::with_capacity(n_tokens * 4);
    for i in 0..(n_tokens * 4) {
        let mut block: BlockQ8_K = unsafe { std::mem::zeroed() };
        fill_q8_k_random(&mut block, i as u32 + 1000);
        inputs_q8_k.push(block);
    }

    let inputs_interleaved =
        repack_input_q8_k(&inputs_q8_k, n_tokens, in_features);

    // Create output buffer
    let mut output: Vec<f32> = vec![0.0; n_tokens * out_features];

    let nb = in_features / QK_K;
    let schedule = compute_chunk_schedule(out_features, n_tokens, n_threads);

    let task = InterleavedGemmTask {
        gemm_type: GemmType::Q4K,
        weight_ptr: weights_interleaved.as_ptr() as *const u8,
        input_ptr: inputs_interleaved.as_ptr(),
        output_ptr: output.as_mut_ptr(),
        nb,
        out_features,
        n_tokens,
        schedule,
    };

    // Execute batch GEMM
    unsafe {
        batch_gemm_interleaved(&[task], n_threads);
    }

    // Verify output is non-zero
    let sum: f32 = output.iter().sum();
    assert!(sum != 0.0, "Output should not be all zeros");

    // Compare with sequential GEMM
    let mut output_seq: Vec<f32> = vec![0.0; n_tokens * out_features];
    unsafe {
        infer_train::backend::arm::interleaved_gemm::gemm_q4_k_x8_q8_k_x4(
            &weights_interleaved,
            &inputs_interleaved,
            &mut output_seq,
            out_features,
            in_features,
            n_tokens,
            n_threads,
        );
    }

    // Outputs should match
    for i in 0..output.len() {
        let diff = (output[i] - output_seq[i]).abs();
        assert!(
            diff < 1e-3,
            "Output mismatch at {}: batch={} vs seq={}",
            i,
            output[i],
            output_seq[i]
        );
    }
}

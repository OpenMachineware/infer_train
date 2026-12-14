// Debug NEON fused quantization correctness
use infer_train::types::{BlockQ8_K, BlockQ8_Kx4, QK_K};

fn main() {
    let hidden_size = 4096;
    let n_tokens = 4; // Just one group
    let nb_per_group = hidden_size / QK_K;

    // Generate test input with known pattern
    let mut input = vec![0.0f32; n_tokens * hidden_size];
    for i in 0..input.len() {
        input[i] = ((i % 256) as f32 - 128.0) / 127.0; // [-1, 1] pattern
    }

    // Scalar fused
    let mut output_scalar = vec![unsafe { std::mem::zeroed() }; nb_per_group];
    infer_train::backend::arm::quant::quantize_f32_to_q8_k_x4(
        &input,
        &mut output_scalar,
        hidden_size,
    );

    // NEON fused
    let mut output_neon = vec![unsafe { std::mem::zeroed() }; nb_per_group];
    unsafe {
        infer_train::backend::arm::quant::quantize_f32_to_q8_k_x4_neon(
            &input,
            &mut output_neon,
            hidden_size,
        );
    }

    // Compare first block
    println!("=== First Block Comparison ===");
    println!("Scales (d):");
    println!("  Scalar: {:?}", output_scalar[0].d);
    println!("  NEON:   {:?}", output_neon[0].d);

    println!("\nFirst 32 qs bytes:");
    println!("  Scalar: {:?}", &output_scalar[0].qs[0..32]);
    println!("  NEON:   {:?}", &output_neon[0].qs[0..32]);

    // Check bsums computation - compute expected values from qs
    println!("\n=== Bsums Analysis ===");
    println!("First 16 bsums:");
    println!("  Scalar: {:?}", &output_scalar[0].bsums[0..16]);
    println!("  NEON:   {:?}", &output_neon[0].bsums[0..16]);

    // Compute expected bsums[0] from scalar qs
    // bsums[0] = sum of qs elements where bsum_idx = 0
    // For j = 0..1023, bsum_idx = (((j & 15) >> 2) << 2) + ((j >> 8) << 4) + ((j >> 6) & 3)
    // bsums[0] includes j in {0,1,2,3, 16,17,18,19, 32,33,34,35, 48,49,50,51} (first 16 values)
    let mut expected_bsum_0_scalar = 0i16;
    for j in 0..16 {
        let bsum_idx =
            (((j & 15) >> 2) << 2) + ((j >> 8) << 4) + ((j >> 6) & 3);
        if bsum_idx == 0 {
            expected_bsum_0_scalar += output_scalar[0].qs[j] as i16;
        }
    }
    println!(
        "\nExpected bsums[0] from scalar qs[0..16]: {}",
        expected_bsum_0_scalar
    );

    // Now compute full expected bsums[0] (all 16 elements)
    let mut full_expected_bsum_0 = 0i16;
    for j in 0..1024 {
        let bsum_idx =
            (((j & 15) >> 2) << 2) + ((j >> 8) << 4) + ((j >> 6) & 3);
        if bsum_idx == 0 {
            full_expected_bsum_0 += output_scalar[0].qs[j] as i16;
        }
    }
    println!("Full expected bsums[0] from all qs: {}", full_expected_bsum_0);
    println!("Actual scalar bsums[0]: {}", output_scalar[0].bsums[0]);
    println!("Actual NEON bsums[0]: {}", output_neon[0].bsums[0]);
}

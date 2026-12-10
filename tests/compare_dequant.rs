// Compare manual dequantization with vec_dot using known data
use infer_train::backend::arm::vec_dot::vec_dot_q5_k_q8_k;
use infer_train::types::{BlockQ5_K, BlockQ8_K, QK_K};

fn get_scale_min_k4(j: usize, scales: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let d = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (d, m)
    }
}

fn dequantize_q5_k_block(block: &BlockQ5_K) -> Vec<f32> {
    let mut result = vec![0.0f32; QK_K];

    let d = half::f16::from_bits(block.d).to_f32();
    let dmin = half::f16::from_bits(block.dmin).to_f32();

    let ql = &block.qs;
    let qh = &block.qh;

    let mut is = 0;
    let mut u1: u8 = 1;
    let mut u2: u8 = 2;
    let mut ql_offset = 0; // Offset into ql array

    for j in 0..4 {
        // 4 iterations of 64 elements each
        let (sc0, m0) = get_scale_min_k4(is, &block.scales);
        let (sc1, m1) = get_scale_min_k4(is + 1, &block.scales);
        let d1 = d * sc0 as f32;
        let m1_val = dmin * m0 as f32;
        let d2 = d * sc1 as f32;
        let m2_val = dmin * m1 as f32;

        let out_base = j * 64; // Output element base

        for l in 0..32 {
            let q5 = (ql[ql_offset + l] & 0x0F) as i32
                + if qh[l] & u1 != 0 { 16 } else { 0 };
            result[out_base + l] = d1 * q5 as f32 - m1_val;
        }

        for l in 0..32 {
            let q5 = (ql[ql_offset + l] >> 4) as i32
                + if qh[l] & u2 != 0 { 16 } else { 0 };
            result[out_base + 32 + l] = d2 * q5 as f32 - m2_val;
        }

        ql_offset += 32;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }

    result
}

fn main() {
    println!("=== Known Data Test ===\n");

    let mut q5_block: BlockQ5_K = unsafe { std::mem::zeroed() };
    let mut q8_block: BlockQ8_K = unsafe { std::mem::zeroed() };

    // All scales = 2, all mins = 1
    let scales: [u8; 8] = [2; 8];
    let mins: [u8; 8] = [1; 8];

    // Encode scales
    for j in 0..4 {
        q5_block.scales[j] = scales[j] & 0x3F;
        q5_block.scales[j + 4] = mins[j] & 0x3F;
    }
    for j in 4..8 {
        q5_block.scales[j - 4] |= (scales[j] >> 4) << 6;
        q5_block.scales[j] |= (mins[j] >> 4) << 6;
        q5_block.scales[j + 4] = (scales[j] & 0x0F) | ((mins[j] & 0x0F) << 4);
    }

    q5_block.d = half::f16::to_bits(half::f16::from_f32(1.0));
    q5_block.dmin = half::f16::to_bits(half::f16::from_f32(0.5));

    // All qs = 0x88 (both nibbles = 8)
    for i in 0..128 {
        q5_block.qs[i] = 0x88;
    }

    // All qh bits = 0 (no high bits)
    for i in 0..32 {
        q5_block.qh[i] = 0;
    }

    // Q8 values
    q8_block.d = 1.0;
    for i in 0..256 {
        q8_block.qs[i] = 1;
    }
    for g in 0..16 {
        q8_block.bsums[g] = 16;
    }

    // Manual calculation:
    // Each q5 = 8 (no high bit)
    // scale = 2, min = 1, d = 1, dmin = 0.5
    // dequantized = d * scale * q5 - dmin * min
    //             = 1 * 2 * 8 - 0.5 * 1
    //             = 16 - 0.5 = 15.5
    // dot product = 15.5 * 256 = 3968

    println!("Expected q5 value: {}", 8);
    println!(
        "Expected dequantized: {} * {} * {} - {} * {} = {}",
        1.0,
        2,
        8,
        0.5,
        1,
        1.0 * 2.0 * 8.0 - 0.5 * 1.0
    );
    println!(
        "Expected dot product: {} * 256 = {}",
        1.0 * 2.0 * 8.0 - 0.5 * 1.0,
        (1.0 * 2.0 * 8.0 - 0.5 * 1.0) * 256.0
    );

    // Manual dequant
    let q5_dequant = dequantize_q5_k_block(&q5_block);
    println!("\nFirst 5 dequantized values: {:?}", &q5_dequant[0..5]);

    // vec_dot
    let result_vecdot = vec_dot_q5_k_q8_k(&[q5_block], &[q8_block]);
    println!("\nvec_dot result: {}", result_vecdot);

    // Manual dot product from dequantized values
    let result_manual: f32 = q5_dequant
        .iter()
        .zip(q8_block.qs.iter())
        .map(|(q5, q8)| q5 * *q8 as f32)
        .sum();
    println!("Manual dot product: {}", result_manual);

    // Debug: check q8 values
    println!("\nFirst 5 Q8 values: {:?}", &q8_block.qs[0..5]);
    println!("Q8 sum: {}", q8_block.qs.iter().map(|&x| x as i32).sum::<i32>());

    // Debug: check q5 dequant sum
    let q5_sum: f32 = q5_dequant.iter().sum();
    println!("Q5 dequant sum: {}", q5_sum);

    // Debug: manual iteration
    let mut manual_sum = 0.0f32;
    for i in 0..10 {
        manual_sum += q5_dequant[i] * q8_block.qs[i] as f32;
        println!(
            "  i={}, q5={}, q8={}, product={}",
            i,
            q5_dequant[i],
            q8_block.qs[i],
            q5_dequant[i] * q8_block.qs[i] as f32
        );
    }

    // Debug: check all unique values
    let mut unique_values = std::collections::HashSet::new();
    for v in &q5_dequant {
        unique_values.insert((*v * 100.0) as i32);
    }
    println!("Unique dequantized values (rounded * 100): {:?}", unique_values);

    // Count how many of each value
    let mut counts = std::collections::HashMap::new();
    for v in &q5_dequant {
        let key = (*v * 100.0) as i32;
        *counts.entry(key).or_insert(0) += 1;
    }
    println!("Value counts: {:?}", counts);

    println!("\nDifference: {}", (result_vecdot - result_manual).abs());
}

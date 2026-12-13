// Test single block GEMM to verify correctness
use infer_train::backend::arm::vec_dot::vec_dot_q5_k_q8_k;
use infer_train::types::{BlockQ5_K, BlockQ8_K, QK_K};

fn fill_q5_k_random(block: &mut BlockQ5_K, seed: u32) {
    let mut rng = seed;
    let next = |rng: &mut u32| {
        *rng = rng.wrapping_mul(1103515245).wrapping_add(12345);
        (*rng >> 16) as u8
    };

    block.d =
        half::f16::to_bits(half::f16::from_f32(0.5 + (seed % 10) as f32 * 0.1));
    block.dmin =
        half::f16::to_bits(half::f16::from_f32(0.1 + (seed % 5) as f32 * 0.05));

    let mut scales = [0u8; 8];
    let mut mins = [0u8; 8];
    for i in 0..8 {
        scales[i] = next(&mut rng) % 64;
        mins[i] = next(&mut rng) % 64;
    }

    // Pack scales and mins using get_scale_min_k4 format
    // For j < 4:
    //   d = scales[j] & 0x3F, m = scales[j+4] & 0x3F
    // For j >= 4:
    //   d = (scales[j+4] & 0x0F) | ((scales[j-4] >> 6) << 4)
    //   m = (scales[j+4] >> 4) | ((scales[j] >> 6) << 4)

    for i in 0..12 {
        block.scales[i] = 0;
    }

    // For j = 0..3
    for j in 0..4 {
        block.scales[j] = scales[j] & 0x3F; // d for j < 4
        block.scales[j + 4] = mins[j] & 0x3F; // m for j < 4
    }

    // For j = 4..7: need to encode into scales[8..11] and high bits
    for j in 4..8 {
        // d: low 4 bits go to scales[j+4] low nibble
        // d: high 2 bits go to scales[j-4] high 2 bits
        // m: low 4 bits go to scales[j+4] high nibble
        // m: high 2 bits go to scales[j] high 2 bits

        // Set d's high 2 bits in scales[j-4]
        block.scales[j - 4] =
            (block.scales[j - 4] & 0x3F) | ((scales[j] >> 4) << 6);

        // Set m's high 2 bits in scales[j]
        block.scales[j] = (block.scales[j] & 0x3F) | ((mins[j] >> 4) << 6);

        // Set both d's low 4 bits and m's low 4 bits in scales[j+4]
        block.scales[j + 4] = (scales[j] & 0x0F) | ((mins[j] & 0x0F) << 4);
    }

    for i in 0..128 {
        block.qs[i] = next(&mut rng);
    }

    for i in 0..32 {
        block.qh[i] = next(&mut rng);
    }
}

fn fill_q8_k_random(block: &mut BlockQ8_K, seed: u32) {
    let mut rng = seed;
    let next_i8 = |rng: &mut u32| {
        *rng = rng.wrapping_mul(1103515245).wrapping_add(12345);
        ((*rng >> 16) as i8) % 64
    };

    block.d = 0.3 + (seed % 5) as f32 * 0.1;

    for i in 0..256 {
        block.qs[i] = next_i8(&mut rng);
    }

    for g in 0..16 {
        let mut sum: i16 = 0;
        for i in 0..16 {
            sum += block.qs[g * 16 + i] as i16;
        }
        block.bsums[g] = sum;
    }
}

// Manual dequantization for verification
// Follows reference's dequantize_row_q5_K exactly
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

    // 4 iterations of 64 elements each
    for j in 0..4 {
        // Get scales/mins using get_scale_min_k4
        let (sc0, m0) = get_scale_min_k4(is, &block.scales);
        let (sc1, m1) = get_scale_min_k4(is + 1, &block.scales);
        let d1 = d * sc0 as f32;
        let m1_val = dmin * m0 as f32;
        let d2 = d * sc1 as f32;
        let m2_val = dmin * m1 as f32;

        let out_base = j * 64; // Output element base

        // First 32 elements: use low nibble of qs, bit u1 of qh
        for l in 0..32 {
            let q5 = (ql[ql_offset + l] & 0x0F) as i32
                + if qh[l] & u1 != 0 { 16 } else { 0 };
            result[out_base + l] = d1 * q5 as f32 - m1_val;
        }

        // Next 32 elements: use high nibble of qs, bit u2 of qh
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

fn get_scale_min_k4(j: usize, scales: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let d = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (d, m)
    }
}

fn dequantize_q8_k_block(block: &BlockQ8_K) -> Vec<f32> {
    let mut result = vec![0.0f32; QK_K];
    for i in 0..QK_K {
        result[i] = block.d * block.qs[i] as f32;
    }
    result
}

fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn main() {
    println!("=== Single Block Verification ===\n");

    // Create a single Q5_K block
    let mut q5_block = unsafe { std::mem::zeroed() };
    fill_q5_k_random(&mut q5_block, 42);

    // Create a single Q8_K block
    let mut q8_block = unsafe { std::mem::zeroed() };
    fill_q8_k_random(&mut q8_block, 123);

    // Method 1: Use vec_dot function
    let result_vecdot = unsafe { vec_dot_q5_k_q8_k(&[q5_block], &[q8_block]) };

    // Method 2: Dequantize and compute dot product
    let q5_dequant = dequantize_q5_k_block(&q5_block);
    let q8_dequant = dequantize_q8_k_block(&q8_block);
    let result_manual = dot_product(&q5_dequant, &q8_dequant);

    println!("vec_dot result:  {}", result_vecdot);
    println!("Manual dequant:  {}", result_manual);
    println!("Difference:      {}", (result_vecdot - result_manual).abs());

    if (result_vecdot - result_manual).abs() < 1.0 {
        println!("✓ Single block verification passed!");
    } else {
        println!("✗ Single block verification failed!");
        println!("\nFirst 16 Q5 dequantized values: {:?}", &q5_dequant[0..16]);
        println!("First 16 Q8 dequantized values: {:?}", &q8_dequant[0..16]);
    }
}

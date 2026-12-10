// Minimal Q4_0 GEMV debug test - trace each step

fn main() {
    // Test the NEON operations manually
    unsafe {
        use std::arch::aarch64::*;

        // Create a simple Q4_0x8 block with known values
        // All bytes are 0x77 (which represents signed value 7 after XOR)
        let mut q4_qs: [u8; 128] = [0x77; 128];

        // Create a simple Q8_0 block with all 127s
        let q8_qs: [i8; 32] = [127; 32];

        println!("Expected output per column: 32.0");

        let m_f0 = vdupq_n_u8(0xF0);

        // Load 8 bytes for column 0, k=0
        let q4_8bytes = vld1_u8(q4_qs.as_ptr());
        let q4_16 = vcombine_u8(q4_8bytes, vdup_n_u8(0));

        // Print q4_16 bytes
        let mut q4_bytes: [u8; 16] = [0; 16];
        vst1q_u8(
            q4_bytes.as_mut_ptr(),
            vreinterpretq_u8_s8(vreinterpretq_s8_u8(q4_16)),
        );
        println!("q4_16 bytes: {:02X?}", q4_bytes);

        // Shift and mask
        let v0 = vreinterpretq_s8_u8(vshlq_n_u8(q4_16, 4));
        let v1 = vreinterpretq_s8_u8(vandq_u8(q4_16, m_f0));

        // Print v0 and v1
        let mut v0_bytes: [i8; 16] = [0; 16];
        let mut v1_bytes: [i8; 16] = [0; 16];
        vst1q_s8(v0_bytes.as_mut_ptr(), v0);
        vst1q_s8(v1_bytes.as_mut_ptr(), v1);
        println!("v0 (shifted): {:?}", v0_bytes);
        println!("v1 (masked): {:?}", v1_bytes);

        // Load Q8 values for k=0
        let q8_low = vld1q_s8(q8_qs.as_ptr());
        let q8_high = vld1q_s8(q8_qs.as_ptr().add(16));

        let mut q8_low_bytes: [i8; 16] = [0; 16];
        let mut q8_high_bytes: [i8; 16] = [0; 16];
        vst1q_s8(q8_low_bytes.as_mut_ptr(), q8_low);
        vst1q_s8(q8_high_bytes.as_mut_ptr(), q8_high);
        println!("q8_low: {:?}", q8_low_bytes);
        println!("q8_high: {:?}", q8_high_bytes);

        // Dot products
        let sumi_0 = vdotq_s32(vdupq_n_s32(0), v0, q8_low);
        let sumi_1 = vdotq_s32(vdupq_n_s32(0), v1, q8_high);

        let mut sumi_0_lanes: [i32; 4] = [0; 4];
        let mut sumi_1_lanes: [i32; 4] = [0; 4];
        vst1q_s32(sumi_0_lanes.as_mut_ptr(), sumi_0);
        vst1q_s32(sumi_1_lanes.as_mut_ptr(), sumi_1);
        println!("sumi_0 lanes: {:?}", sumi_0_lanes);
        println!("sumi_1 lanes: {:?}", sumi_1_lanes);

        let total_0 = vaddvq_s32(sumi_0);
        let total_1 = vaddvq_s32(sumi_1);

        println!("total_0: {}", total_0);
        println!("total_1: {}", total_1);
        println!("(total_0 + total_1) >> 4: {}", (total_0 + total_1) >> 4);

        // Explanation:
        // v0 = [112, 112, 112, 112, 112, 112, 112, 112, 0, 0, 0, 0, 0, 0, 0, 0]
        // v1 = [112, 112, 112, 112, 112, 112, 112, 112, 0, 0, 0, 0, 0, 0, 0, 0]
        // q8_low = [127, 127, ...]
        // q8_high = [127, 127, ...]
        //
        // vdotq_s32:
        // - Lane 0: v0[0..3] * q8_low[0..3] = 112*127 * 4 = 5696
        // - Lane 1: v0[4..7] * q8_low[4..7] = 112*127 * 4 = 5696
        // - Lane 2: v0[8..11] * q8_low[8..11] = 0
        // - Lane 3: v0[12..15] * q8_low[12..15] = 0
        //
        // total_0 = 5696 + 5696 + 0 + 0 = 11392
        // total_1 = same = 11392
        // sum >> 4 = (11392 + 11392) >> 4 = 22784 >> 4 = 1424
        //
        // But we have 8 valid elements, each contributing 112 * 127 = 14224
        // So total should be 8 * 14224 = 113792? No, the dot product groups by 4.
        //
        // Actually: lane 0 = sum of 4 products = 4 * 112 * 127 = 5696
        //           lane 1 = sum of 4 products = 4 * 112 * 127 = 5696
        //           total = 11392
        //
        // This is for 8 elements (low nibbles).
        // For high nibbles: same, total = 11392
        // Grand total >> 4 = 22784 >> 4 = 1424
        //
        // For k=0 and k=1 combined: 1424 * 2 = 2848
        // With scales (1/7) * (1/127): 2848 / 889 = 3.2... not 32.0
        //
        // Something's wrong. Let me check the expected value again.
        //
        // For each column:
        // - 32 Q4 values, each = (nibble - 8) * scale = (15 - 8) * (1/7) = 1.0
        // - 32 Q8 values, each = 127 * (1/127) = 1.0
        // - Expected sum = 32 * 1.0 * 1.0 = 32.0
        //
        // But with XOR mask:
        // - Stored nibble = 15 XOR 8 = 7
        // - After shift: 7 << 4 = 112
        // - After dot and >> 4: 112 * 127 >> 4 = 889
        //
        // For 32 values: 32 * 889 = 28448
        // But we're computing something different...

        // Let me trace through for ONE element:
        // Q4: unsigned 15, stored as 7 after XOR
        // v0 = 7 << 4 = 112
        // q8 = 127
        // Product = 112 * 127 = 14224
        // After >> 4: 889
        //
        // This represents 7 * 127 = 889, correct!
        //
        // For 8 elements: 8 * 889 = 7112
        // For low nibbles of k=0: 8 elements -> 7112
        // For high nibbles of k=0: 8 elements -> 7112
        // For k=0 total before >> 4: 8 * 14224 + 8 * 14224 = 227840
        // Hmm, that's not what we computed above.
        //
        // Let me recalculate:
        // Each element: (7 << 4) * 127 = 14224
        // 8 elements for low nibbles: 8 * 14224 = 113792
        // But dot product gives 11392? There's a factor of 10 difference!
        //
        // Ah! The dot product sums 4 products per lane, then vaddvq sums all lanes.
        // Lane 0: 4 products = 4 * 14224? No, each product is 112 * 127 = 14224.
        // Lane 0 = sum of v0[0..3] * q8[0..3] = (112*127 + 112*127 + 112*127 + 112*127) = 4 * 14224 = 56896
        // That's not 5696...
        //
        // Wait, 112 * 127 = 14224. Let me check: 112 * 100 = 11200, 112 * 27 = 3024, total = 14224. Correct.
        // So lane 0 should be 4 * 14224 = 56896.
        // But we're getting 5696... that's off by a factor of 10!
        //
        // Oh wait, I think I see the issue. The dot product is:
        // lane[i] = sum(v[4*i + 0..3] * w[4*i + 0..3])
        //
        // With v0 = [112, 112, 112, 112, 112, 112, 112, 112, 0, ...]
        //      q8  = [127, 127, 127, 127, 127, 127, 127, 127, 127, ...]
        //
        // Lane 0: v0[0]*q8[0] + v0[1]*q8[1] + v0[2]*q8[2] + v0[3]*q8[3]
        //       = 112*127 + 112*127 + 112*127 + 112*127
        //       = 4 * (112*127) = 4 * 14224 = 56896
        //
        // But I printed 5696, which is 4 * 1424. So 14224 was truncated to 1424 somewhere.
        //
        // Actually wait - 112 * 127 = 14224, but that's larger than 127*127 = 16129, which fits in int8.
        // But the NEON dot product accumulates into int32, so overflow shouldn't happen.
        //
        // Let me check if the q4 data is actually 0x77.
        // 0x77 = 119 in decimal, not 7 in the high nibble!
        //
        // Ah! I set q4_qs = [0x77; 128]. But 0x77 as a byte has:
        // - Low nibble: 7
        // - High nibble: 7
        //
        // So the values are correct. Let me re-check the multiplication.
        //
        // After XOR with 0x88:
        // - Original: 0xFF (15 in both nibbles)
        // - After XOR: 0x77
        // - Low nibble: 7
        // - High nibble: 7
        //
        // v0 = 0x77 << 4 = 0x70 = 112 (as int8, still positive)
        // v1 = 0x77 & 0xF0 = 0x70 = 112
        //
        // 112 * 127 = 14224
        //
        // But vdotq_s32 uses int8 inputs and accumulates into int32.
        // The result should be correct.
        //
        // Let me check if there's an issue with the test data.
    }
}

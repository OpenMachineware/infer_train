// Test scales encoding and decoding for Q5_K

fn encode_scales(scales: &[u8; 8], mins: &[u8; 8]) -> [u8; 12] {
    let mut block_scales = [0u8; 12];

    // For j = 0..3: scales[j] stores d, scales[j+4] stores m
    for j in 0..4 {
        block_scales[j] = scales[j] & 0x3F;
        block_scales[j + 4] = mins[j] & 0x3F;
    }

    // For j = 4..7:
    // d = (scales[j+4] & 0x0F) | ((scales[j-4] >> 6) << 4)
    // m = (scales[j+4] >> 4) | ((scales[j] >> 6) << 4)
    for j in 4..8 {
        // d's high 2 bits -> scales[j-4] high 2 bits
        block_scales[j - 4] |= (scales[j] >> 4) << 6;

        // m's high 2 bits -> scales[j] high 2 bits
        block_scales[j] |= (mins[j] >> 4) << 6;

        // d's low 4 bits -> scales[j+4] low nibble
        // m's low 4 bits -> scales[j+4] high nibble
        block_scales[j + 4] = (scales[j] & 0x0F) | ((mins[j] & 0x0F) << 4);
    }

    block_scales
}

fn decode_scales_k4(j: usize, scales: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let d = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (d, m)
    }
}

#[test]
fn test_scales_encoding() {
    let test_scales: [u8; 8] = [10, 20, 30, 40, 50, 60, 15, 25];
    let test_mins: [u8; 8] = [5, 15, 25, 35, 45, 55, 10, 20];

    println!("Original scales: {:?}", test_scales);
    println!("Original mins:   {:?}", test_mins);

    let encoded = encode_scales(&test_scales, &test_mins);
    println!("\nEncoded scales bytes: {:?}", encoded);

    println!("\nDecoded:");
    let mut all_ok = true;
    for j in 0..8 {
        let (d, m) = decode_scales_k4(j, &encoded);
        println!(
            "  j={}: scale={} (expected {}), min={} (expected {})",
            j, d, test_scales[j], m, test_mins[j]
        );
        if d != test_scales[j] || m != test_mins[j] {
            println!("    ✗ MISMATCH!");
            all_ok = false;
        } else {
            println!("    ✓ OK");
        }
    }

    // Test using reference's NEON decoding method
    println!("\n=== Testing NEON-style decoding ===");

    let mut utmp = [0u32; 4];
    utmp[0] =
        u32::from_le_bytes([encoded[0], encoded[1], encoded[2], encoded[3]]);
    utmp[1] =
        u32::from_le_bytes([encoded[4], encoded[5], encoded[6], encoded[7]]);
    utmp[2] =
        u32::from_le_bytes([encoded[8], encoded[9], encoded[10], encoded[11]]);
    utmp[3] = 0;

    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
    let uaux = utmp[1] & KMASK1;
    utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
    utmp[2] = uaux;
    utmp[0] &= KMASK1;

    let scales_neon: [u8; 8] = [
        utmp[0] as u8,
        (utmp[0] >> 8) as u8,
        (utmp[0] >> 16) as u8,
        (utmp[0] >> 24) as u8,
        utmp[1] as u8,
        (utmp[1] >> 8) as u8,
        (utmp[1] >> 16) as u8,
        (utmp[1] >> 24) as u8,
    ];

    let mins_neon: [u8; 8] = [
        utmp[2] as u8,
        (utmp[2] >> 8) as u8,
        (utmp[2] >> 16) as u8,
        (utmp[2] >> 24) as u8,
        utmp[3] as u8,
        (utmp[3] >> 8) as u8,
        (utmp[3] >> 16) as u8,
        (utmp[3] >> 24) as u8,
    ];

    println!("NEON decoded scales: {:?}", scales_neon);
    println!("NEON decoded mins:   {:?}", mins_neon);

    println!("\nComparison:");
    for j in 0..8 {
        if scales_neon[j] != test_scales[j] {
            println!(
                "  Scale[{}]: NEON={}, expected={} ✗",
                j, scales_neon[j], test_scales[j]
            );
            all_ok = false;
        }
        if mins_neon[j] != test_mins[j] {
            println!(
                "  Mins[{}]: NEON={}, expected={} ✗",
                j, mins_neon[j], test_mins[j]
            );
            all_ok = false;
        }
    }

    assert!(all_ok, "Scales encoding/decoding mismatch");
}

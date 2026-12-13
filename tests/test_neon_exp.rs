fn main() {
    test_neon_exp();
}

#[cfg(target_arch = "aarch64")]
fn test_neon_exp() {
    use std::arch::aarch64::*;

    unsafe {
        // Test neon_expf vs standard exp
        let test_vals = [0.0f32, -1.0, 1.0, 0.36787945, 0.5, -0.5];

        for &v in &test_vals {
            let neon_result = neon_expf(vdupq_n_f32(v));
            let std_result = v.exp();
            let neon_val = vgetq_lane_f32(neon_result, 0);
            println!(
                "exp({:.6}) = NEON: {:.6}, std: {:.6}, diff: {:.6}",
                v,
                neon_val,
                std_result,
                (neon_val - std_result).abs()
            );
        }

        // Test full flash attention
        let head_dim = 4;
        let n_kv = 3;
        let q = vec![1.0f32, 0.0, 0.0, 0.0];
        let k =
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let v =
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut output = vec![0.0f32; head_dim];

        infer_train::backend::arm::flash_attn::flash_attn_f32(
            &q,
            &k,
            &v,
            None,
            &mut output,
            head_dim,
            n_kv,
            1.0,
        );

        println!("\nFlash attention output: {:?}", output);
        println!("Expected output[0] ≈ 3.54, actual: {:.6}", output[0]);
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn test_neon_exp() {
    println!("Not running on aarch64");
}

// Copy of neon_expf for testing
#[cfg(target_arch = "aarch64")]
unsafe fn neon_expf(
    x: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let r = vdupq_n_f32(12582912.0);
    let z = vfmaq_f32(r, x, vdupq_n_f32(1.442695f32));
    let n = vsubq_f32(z, r);
    let b = vfmsq_f32(
        vfmsq_f32(x, n, vdupq_n_f32(0.693147f32)),
        n,
        vdupq_n_f32(2.416_839e-7f32),
    );
    let e = vshlq_n_u32(vreinterpretq_u32_f32(z), 23);
    let k = vreinterpretq_f32_u32(vaddq_u32(
        e,
        vreinterpretq_u32_f32(vdupq_n_f32(1.0)),
    ));
    let c = vcagtq_f32(n, vdupq_n_f32(126.0));
    let u = vmulq_f32(b, b);

    let c0 = vdupq_n_f32(0.999892f32);
    let c1 = vdupq_n_f32(0.499567f32);
    let c2 = vdupq_n_f32(0.166614f32);
    let c3 = vdupq_n_f32(0.042003f32);
    let c4 = vdupq_n_f32(0.008266f32);

    let poly1 = vfmaq_f32(c3, c4, b);
    let poly2 = vfmaq_f32(c2, poly1, b);
    let poly3 = vfmaq_f32(c1, poly2, b);
    let poly4 = vmulq_f32(c0, b);
    let j = vfmaq_f32(poly4, poly3, u);

    let c_mask = vreinterpretq_u64_u32(c);
    if vaddvq_u64(c_mask) == 0 {
        return vfmaq_f32(k, j, k);
    }

    let d = vandq_u32(vclezq_f32(n), vdupq_n_u32(2164260864));
    let s1 = vreinterpretq_f32_u32(vaddq_u32(d, vdupq_n_u32(2130706432)));
    let s2 = vreinterpretq_f32_u32(vsubq_u32(e, d));
    vbslq_f32(
        vcagtq_f32(n, vdupq_n_f32(192.0)),
        vmulq_f32(s1, s1),
        vbslq_f32(c, vmulq_f32(vfmaq_f32(s2, s2, j), s1), vfmaq_f32(k, k, j)),
    )
}

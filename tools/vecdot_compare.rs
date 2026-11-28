//! 直接对比我们的 vec_dot 和 llama.cpp 风格的实现

use std::arch::aarch64::*;
use std::hint::black_box;
use std::time::Instant;

const QK_K: usize = 256;

#[repr(C, align(16))]
struct BlockQ4K {
    d: half::f16,
    dmin: half::f16,
    scales: [u8; 12],
    qs: [u8; 128], // QK_K/2 = 256/2 = 128
}

#[repr(C, align(16))]
struct BlockQ8K {
    d: half::f16,
    bsums: [i16; 16],
    qs: [i8; 256],
}

fn main() {
    let nb = 16; // 与 llama.cpp 一致
    let n_iter = 500_000; // 与 llama.cpp 一致

    // 创建测试数据
    let mut x: Vec<BlockQ4K> = (0..nb)
        .map(|i| BlockQ4K {
            d: half::f16::from_f32(1.0 + (i % 10) as f32 * 0.1),
            dmin: half::f16::from_f32(0.0),
            scales: {
                let mut s = [0u8; 12];
                for j in 0..12 {
                    s[j] = ((i * 7 + j * 3) % 64) as u8;
                }
                s
            },
            qs: {
                let mut q = [0u8; 128];
                for j in 0..128 {
                    q[j] = ((i * 11 + j * 5) % 256) as u8;
                }
                q
            },
        })
        .collect();

    let mut y: Vec<BlockQ8K> = (0..nb)
        .map(|i| BlockQ8K {
            d: half::f16::from_f32(1.0 + (i % 5) as f32 * 0.2),
            bsums: {
                let mut b = [0i16; 16];
                for j in 0..16 {
                    b[j] = ((i * 3 + j * 7) % 128 - 64) as i16;
                }
                b
            },
            qs: {
                let mut q = [0i8; 256];
                for j in 0..256 {
                    q[j] = ((i * 17 + j * 13) % 256 - 128) as i8;
                }
                q
            },
        })
        .collect();

    // Warmup
    let mut result = 0.0f32;
    for _ in 0..1000 {
        result += unsafe { vec_dot_q4_k_q8_k_our(&x, &y) };
    }

    // 测试 - 与 llama.cpp 方式一致：一次处理所有 nb 个 block
    // 使用 black_box 防止编译器将常量计算提升到循环外
    let start = std::time::Instant::now();
    let mut acc = 0.0f32;
    for _ in 0..n_iter {
        // 每次迭代都使用 black_box 来防止编译器优化
        let x_ref = black_box(&x);
        let y_ref = black_box(&y);
        acc += unsafe { vec_dot_q4_k_q8_k_our(x_ref, y_ref) };
    }
    result = black_box(acc);
    let our_ns = start.elapsed().as_nanos() as f64;
    let our_ms = our_ns / 1_000_000.0;

    // 防止被优化掉
    if result > 1e30 {
        println!("{}", result);
    }

    // 一次调用处理 nb * QK_K 个元素
    let elements_per_call = nb * QK_K;
    let our_gflops = 2.0 * elements_per_call as f64 * n_iter as f64
        / (our_ms / 1000.0)
        / 1e9;

    println!("=== vec_dot 性能测试 ===");
    println!("nb={}, {} iterations, {} ms", nb, n_iter, our_ms);
    println!("GFLOPS: {:.2}", our_gflops);
    println!(
        "每次调用: {:.2} ns ({} blocks)",
        our_ms * 1e6 / n_iter as f64,
        nb
    );
    println!();
    println!("llama.cpp gate_proj: 205 GFLOPS");
    println!("差距: {:.2}x", 205.0 / our_gflops);
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_q4_k_q8_k_our(x: &[BlockQ4K], y: &[BlockQ8K]) -> f32 {
    let nb = x.len();
    let m4b = vdupq_n_u8(0x0F);
    let vzero = vdupq_n_s32(0);

    let mut sum = 0.0f32;

    for i in 0..nb {
        let x_i = &x[i];
        let y_i = &y[i];

        let d = y_i.d.to_f32() * x_i.d.to_f32();

        let scales = x_i.scales.as_ptr();
        let q4 = x_i.qs.as_ptr();
        let q8 = y_i.qs.as_ptr();

        let mut sumi1 = 0i32;
        let mut sumi2 = 0i32;

        // Unrolled loop (4 iterations)
        // Iteration 0
        let q4bits = vld1q_u8_x2(q4);
        let q8bytes = vld1q_s8_x2(q8);
        let q4l_0 = vreinterpretq_s8_u8(vandq_u8(q4bits.0, m4b));
        let q4l_1 = vreinterpretq_s8_u8(vandq_u8(q4bits.1, m4b));
        let p1 =
            vdotq_s32(vdotq_s32(vzero, q4l_0, q8bytes.0), q4l_1, q8bytes.1);
        sumi1 += vaddvq_s32(p1) * *scales as i32;

        let q8bytes2 = vld1q_s8_x2(q8.add(32));
        let q4h_0 = vreinterpretq_s8_u8(vshrq_n_u8(q4bits.0, 4));
        let q4h_1 = vreinterpretq_s8_u8(vshrq_n_u8(q4bits.1, 4));
        let p2 =
            vdotq_s32(vdotq_s32(vzero, q4h_0, q8bytes2.0), q4h_1, q8bytes2.1);
        sumi2 += vaddvq_s32(p2) * *scales.add(1) as i32;

        // Iteration 1
        let q4bits = vld1q_u8_x2(q4.add(32));
        let q8bytes = vld1q_s8_x2(q8.add(64));
        let q4l_0 = vreinterpretq_s8_u8(vandq_u8(q4bits.0, m4b));
        let q4l_1 = vreinterpretq_s8_u8(vandq_u8(q4bits.1, m4b));
        let p1 =
            vdotq_s32(vdotq_s32(vzero, q4l_0, q8bytes.0), q4l_1, q8bytes.1);
        sumi1 += vaddvq_s32(p1) * *scales.add(2) as i32;

        let q8bytes2 = vld1q_s8_x2(q8.add(96));
        let q4h_0 = vreinterpretq_s8_u8(vshrq_n_u8(q4bits.0, 4));
        let q4h_1 = vreinterpretq_s8_u8(vshrq_n_u8(q4bits.1, 4));
        let p2 =
            vdotq_s32(vdotq_s32(vzero, q4h_0, q8bytes2.0), q4h_1, q8bytes2.1);
        sumi2 += vaddvq_s32(p2) * *scales.add(3) as i32;

        // Iteration 2
        let q4bits = vld1q_u8_x2(q4.add(64));
        let q8bytes = vld1q_s8_x2(q8.add(128));
        let q4l_0 = vreinterpretq_s8_u8(vandq_u8(q4bits.0, m4b));
        let q4l_1 = vreinterpretq_s8_u8(vandq_u8(q4bits.1, m4b));
        let p1 =
            vdotq_s32(vdotq_s32(vzero, q4l_0, q8bytes.0), q4l_1, q8bytes.1);
        sumi1 += vaddvq_s32(p1) * *scales.add(4) as i32;

        let q8bytes2 = vld1q_s8_x2(q8.add(160));
        let q4h_0 = vreinterpretq_s8_u8(vshrq_n_u8(q4bits.0, 4));
        let q4h_1 = vreinterpretq_s8_u8(vshrq_n_u8(q4bits.1, 4));
        let p2 =
            vdotq_s32(vdotq_s32(vzero, q4h_0, q8bytes2.0), q4h_1, q8bytes2.1);
        sumi2 += vaddvq_s32(p2) * *scales.add(5) as i32;

        // Iteration 3
        let q4bits = vld1q_u8_x2(q4.add(96));
        let q8bytes = vld1q_s8_x2(q8.add(192));
        let q4l_0 = vreinterpretq_s8_u8(vandq_u8(q4bits.0, m4b));
        let q4l_1 = vreinterpretq_s8_u8(vandq_u8(q4bits.1, m4b));
        let p1 =
            vdotq_s32(vdotq_s32(vzero, q4l_0, q8bytes.0), q4l_1, q8bytes.1);
        sumi1 += vaddvq_s32(p1) * *scales.add(6) as i32;

        let q8bytes2 = vld1q_s8_x2(q8.add(224));
        let q4h_0 = vreinterpretq_s8_u8(vshrq_n_u8(q4bits.0, 4));
        let q4h_1 = vreinterpretq_s8_u8(vshrq_n_u8(q4bits.1, 4));
        let p2 =
            vdotq_s32(vdotq_s32(vzero, q4h_0, q8bytes2.0), q4h_1, q8bytes2.1);
        sumi2 += vaddvq_s32(p2) * *scales.add(7) as i32;

        sum += d * (sumi1 + sumi2) as f32;
    }

    sum
}

#[inline(always)]
unsafe fn vld1q_u8_x2(ptr: *const u8) -> (uint8x16_t, uint8x16_t) {
    (vld1q_u8(ptr), vld1q_u8(ptr.add(16)))
}

#[inline(always)]
unsafe fn vld1q_s8_x2(ptr: *const i8) -> (int8x16_t, int8x16_t) {
    (vld1q_s8(ptr), vld1q_s8(ptr.add(16)))
}

/// Single block vec_dot for proper benchmarking
#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_q4_k_q8_k_one(x: &BlockQ4K, y: &BlockQ8K) -> f32 {
    let m4b = vdupq_n_u8(0x0F);
    let vzero = vdupq_n_s32(0);

    let d = y.d.to_f32() * x.d.to_f32();

    let scales = x.scales.as_ptr();
    let q4 = x.qs.as_ptr();
    let q8 = y.qs.as_ptr();

    let mut sumi1 = 0i32;
    let mut sumi2 = 0i32;

    for j in 0..4 {
        let q4bits = vld1q_u8_x2(q4.add(j * 32));
        let q8bytes0 = vld1q_s8_x2(q8.add(j * 64));
        let q8bytes1 = vld1q_s8_x2(q8.add(j * 64 + 32));

        let q4l_0 = vreinterpretq_s8_u8(vandq_u8(q4bits.0, m4b));
        let q4l_1 = vreinterpretq_s8_u8(vandq_u8(q4bits.1, m4b));

        let p1 =
            vdotq_s32(vdotq_s32(vzero, q4l_0, q8bytes0.0), q4l_1, q8bytes0.1);
        sumi1 += vaddvq_s32(p1) * *scales.add(j * 2) as i32;

        let q4h_0 = vreinterpretq_s8_u8(vshrq_n_u8(q4bits.0, 4));
        let q4h_1 = vreinterpretq_s8_u8(vshrq_n_u8(q4bits.1, 4));

        let p2 =
            vdotq_s32(vdotq_s32(vzero, q4h_0, q8bytes1.0), q4h_1, q8bytes1.1);
        sumi2 += vaddvq_s32(p2) * *scales.add(j * 2 + 1) as i32;
    }

    d * (sumi1 + sumi2) as f32
}

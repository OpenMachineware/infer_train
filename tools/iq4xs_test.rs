// Test IQ4_XS GEMV
use infer_train::backend::arm::gemv::gemv_iq4_xs_transposed;
use infer_train::backend::arm::vec_dot::vec_dot_iq4_xs_q8_k;
use infer_train::types::{BlockIQ4XS, BlockQ8_K, QK_K};

fn main() {
    let in_features = 1024;
    let out_features = 1000; // Test with smaller size first
    let nb = (in_features + QK_K - 1) / QK_K;
    let row_stride = nb * std::mem::size_of::<BlockIQ4XS>();

    println!("Testing IQ4_XS GEMV");
    println!(
        "in_features={}, out_features={}, nb={}, row_stride={}",
        in_features, out_features, nb, row_stride
    );

    // Initialize weights
    let mut weight_data: Vec<u8> = vec![0u8; out_features * row_stride];
    for (i, w) in weight_data.iter_mut().enumerate() {
        *w = ((i + 1) % 256) as u8;
    }

    // Initialize input
    let mut input_q8k: Vec<BlockQ8_K> = vec![unsafe { std::mem::zeroed() }; nb];
    for i in 0..nb {
        input_q8k[i].d = 1.0;
        for j in 0..256 {
            input_q8k[i].qs[j] = 1;
        }
        for j in 0..16 {
            input_q8k[i].bsums[j] = 256;
        }
    }

    let mut output: Vec<f32> = vec![0.0; out_features];

    // Test single vec_dot
    let single_start = std::time::Instant::now();
    let row_blocks: &[BlockIQ4XS] = unsafe {
        std::slice::from_raw_parts(
            weight_data.as_ptr() as *const BlockIQ4XS,
            nb,
        )
    };
    let result = vec_dot_iq4_xs_q8_k(row_blocks, &input_q8k);
    let single_time = single_start.elapsed();
    println!(
        "Single vec_dot: {} us, result={}",
        single_time.as_micros(),
        result
    );

    // Test GEMV with 1 thread
    let start = std::time::Instant::now();
    for _ in 0..100 {
        unsafe {
            gemv_iq4_xs_transposed(
                &weight_data,
                row_stride,
                &input_q8k,
                &mut output,
                out_features,
                in_features,
                1,
            );
        }
    }
    let time_1 = start.elapsed() / 100;
    println!(
        "GEMV 1 thread: {} us for {} rows (avg of 100)",
        time_1.as_micros(),
        out_features
    );

    // Warm up thread pool with 4 threads
    println!("Warming up thread pool...");
    for _ in 0..10 {
        unsafe {
            gemv_iq4_xs_transposed(
                &weight_data,
                row_stride,
                &input_q8k,
                &mut output,
                out_features,
                in_features,
                4,
            );
        }
    }

    // Test GEMV with 4 threads
    let start = std::time::Instant::now();
    for _ in 0..100 {
        unsafe {
            gemv_iq4_xs_transposed(
                &weight_data,
                row_stride,
                &input_q8k,
                &mut output,
                out_features,
                in_features,
                4,
            );
        }
    }
    let time_4 = start.elapsed() / 100;
    println!(
        "GEMV 4 threads: {} us for {} rows (avg of 100)",
        time_4.as_micros(),
        out_features
    );
    println!("Speedup: {:.2}x", time_1.as_secs_f64() / time_4.as_secs_f64());

    // Test full vocab size
    let out_features_full = 151936;
    let mut output_full: Vec<f32> = vec![0.0; out_features_full];
    let weight_full: Vec<u8> = vec![0u8; out_features_full * row_stride];

    // Warm up
    for _ in 0..5 {
        unsafe {
            gemv_iq4_xs_transposed(
                &weight_full,
                row_stride,
                &input_q8k,
                &mut output_full,
                out_features_full,
                in_features,
                4,
            );
        }
    }

    let start = std::time::Instant::now();
    for _ in 0..10 {
        unsafe {
            gemv_iq4_xs_transposed(
                &weight_full,
                row_stride,
                &input_q8k,
                &mut output_full,
                out_features_full,
                in_features,
                4,
            );
        }
    }
    let time_full = start.elapsed() / 10;
    println!(
        "Full vocab (151936 rows) with 4 threads: {} us (avg of 10)",
        time_full.as_micros()
    );
}

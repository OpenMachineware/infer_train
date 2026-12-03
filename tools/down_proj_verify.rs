// Verify down_proj optimization path
use infer_train::backend::arm::{gemm, quant};
use infer_train::types::{BlockQ5_K, BlockQ8_K, QK_K};
use std::time::Instant;

fn main() {
    let hidden_size = 1536;
    let intermediate_size = 8960;
    let n_tokens = 512;
    let n_threads = 8;

    let nb_intermediate = intermediate_size / QK_K;

    println!("Testing down_proj optimization:");
    println!(
        "  hidden_size: {}, intermediate_size: {}",
        hidden_size, intermediate_size
    );
    println!("  n_tokens: {}, n_threads: {}", n_tokens, n_threads);

    // Down weight: hidden_size x intermediate_size (Q5_K)
    let down_weight =
        vec![
            0u8;
            hidden_size * nb_intermediate * std::mem::size_of::<BlockQ5_K>()
        ];

    // F32 input (gate output after SwiGLU)
    let gate_f32 = vec![1.0f32; n_tokens * intermediate_size];

    // Output
    let mut output = vec![0.0f32; n_tokens * hidden_size];

    // Test 1: Quantize + mul_mat_q5_k (original)
    let mut quant_buf =
        vec![
            BlockQ8_K { d: 0.0, qs: [0i8; 256], bsums: [0i16; 16] };
            n_tokens * nb_intermediate
        ];

    // Warmup
    for _ in 0..5 {
        for t in 0..n_tokens {
            quant::quantize_q8_k(
                &gate_f32[t * intermediate_size..(t + 1) * intermediate_size],
                &mut quant_buf[t * nb_intermediate..(t + 1) * nb_intermediate],
            );
        }
        let _ = gemm::mul_mat_q5_k(
            &down_weight,
            0,
            &quant_buf,
            &mut output,
            hidden_size,
            intermediate_size,
            n_tokens,
            n_threads,
        );
    }

    // Benchmark original
    let iterations = 20;
    let start = Instant::now();
    for _ in 0..iterations {
        for t in 0..n_tokens {
            quant::quantize_q8_k(
                &gate_f32[t * intermediate_size..(t + 1) * intermediate_size],
                &mut quant_buf[t * nb_intermediate..(t + 1) * nb_intermediate],
            );
        }
        let _ = gemm::mul_mat_q5_k(
            &down_weight,
            0,
            &quant_buf,
            &mut output,
            hidden_size,
            intermediate_size,
            n_tokens,
            n_threads,
        );
    }
    let time_original =
        start.elapsed().as_nanos() as f64 / iterations as f64 / 1_000_000.0;

    // Test 2: Parallel quantize + mul_mat_q5_k_parallel_safe (optimized)
    let mut quant_buf2 =
        vec![
            BlockQ8_K { d: 0.0, qs: [0i8; 256], bsums: [0i16; 16] };
            n_tokens * nb_intermediate
        ];

    // Warmup
    for _ in 0..5 {
        // Parallel quantization
        unsafe {
            infer_train::backend::thread_pool::parallel_stealing_raw(
                n_tokens,
                n_threads,
                quant_work_fn,
                &QuantWork {
                    gate_ptr: gate_f32.as_ptr() as usize,
                    buf_ptr: quant_buf2.as_mut_ptr() as usize,
                    intermediate_size,
                    nb: nb_intermediate,
                } as *const _ as *const u8,
            );
        }
        let _ = gemm::mul_mat_q5_k_parallel_safe(
            &down_weight,
            0,
            &quant_buf2,
            &mut output,
            hidden_size,
            intermediate_size,
            n_tokens,
            n_threads,
        );
    }

    // Benchmark optimized
    let start = Instant::now();
    for _ in 0..iterations {
        unsafe {
            infer_train::backend::thread_pool::parallel_stealing_raw(
                n_tokens,
                n_threads,
                quant_work_fn,
                &QuantWork {
                    gate_ptr: gate_f32.as_ptr() as usize,
                    buf_ptr: quant_buf2.as_mut_ptr() as usize,
                    intermediate_size,
                    nb: nb_intermediate,
                } as *const _ as *const u8,
            );
        }
        let _ = gemm::mul_mat_q5_k_parallel_safe(
            &down_weight,
            0,
            &quant_buf2,
            &mut output,
            hidden_size,
            intermediate_size,
            n_tokens,
            n_threads,
        );
    }
    let time_optimized =
        start.elapsed().as_nanos() as f64 / iterations as f64 / 1_000_000.0;

    println!("\nResults:");
    println!(
        "  Original (seq quant + mul_mat_q5_k):          {:.2} ms",
        time_original
    );
    println!(
        "  Optimized (parallel quant + parallel_safe):   {:.2} ms",
        time_optimized
    );
    println!("  Speedup: {:.2}x", time_original / time_optimized);
}

#[repr(C)]
struct QuantWork {
    gate_ptr: usize,
    buf_ptr: usize,
    intermediate_size: usize,
    nb: usize,
}

unsafe fn quant_work_fn(token_idx: usize, _tid: usize, data: *const u8) {
    unsafe {
        let work = &*(data as *const QuantWork);
        let gate_slice = std::slice::from_raw_parts(
            (work.gate_ptr as *const f32)
                .add(token_idx * work.intermediate_size),
            work.intermediate_size,
        );
        let buf_slice = std::slice::from_raw_parts_mut(
            (work.buf_ptr as *mut BlockQ8_K).add(token_idx * work.nb),
            work.nb,
        );
        quant::quantize_q8_k(gate_slice, buf_slice);
    }
}

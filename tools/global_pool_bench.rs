// Benchmark GLOBAL_POOL dispatch overhead
use std::time::Instant;

fn main() {
    let reps = 1000;
    let n_threads = 8;

    // Initialize global pool (parallel_stealing_raw does this lazily)

    // Test empty work dispatch
    unsafe fn empty_work(_chunk: usize, _tid: usize, _data: *const u8) {}

    let start = Instant::now();
    for _ in 0..reps {
        unsafe {
            infer_train::backend::thread_pool::parallel_stealing_raw(
                24, // n_chunks like down_proj
                n_threads,
                empty_work,
                std::ptr::null(),
            );
        }
    }
    let time = start.elapsed().as_secs_f64() / reps as f64 * 1e6;
    println!("Empty dispatch (24 chunks): {:.2} us", time);

    // Test with actual chunks like gate_proj
    let start = Instant::now();
    for _ in 0..reps {
        unsafe {
            infer_train::backend::thread_pool::parallel_stealing_raw(
                140, // n_chunks like gate_proj
                n_threads,
                empty_work,
                std::ptr::null(),
            );
        }
    }
    let time2 = start.elapsed().as_secs_f64() / reps as f64 * 1e6;
    println!("Empty dispatch (140 chunks): {:.2} us", time2);
}

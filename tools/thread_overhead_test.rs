// Measure thread pool overhead
use std::time::Instant;

fn main() {
    let n_threads = 8;
    let iterations = 10000;

    // Measure empty work function overhead
    unsafe fn empty_work_fn(_idx: usize, _tid: usize, _data: *const u8) {}

    // Warm up
    for _ in 0..100 {
        unsafe {
            infer_train::backend::thread_pool::parallel_stealing_raw(
                n_threads,
                n_threads,
                empty_work_fn,
                std::ptr::null(),
            );
        }
    }

    // Measure overhead with different chunk counts
    for &n_chunks in &[1, 8, 16, 64, 256] {
        let start = Instant::now();
        for _ in 0..iterations {
            unsafe {
                infer_train::backend::thread_pool::parallel_stealing_raw(
                    n_chunks,
                    n_threads,
                    empty_work_fn,
                    std::ptr::null(),
                );
            }
        }
        let elapsed = start.elapsed();
        let per_call = elapsed.as_nanos() as f64 / iterations as f64;
        println!(
            "n_chunks={:3}: {:.1} ns/call ({:.2} ms total for {} calls)",
            n_chunks,
            per_call,
            elapsed.as_millis(),
            iterations
        );
    }

    // Measure single-threaded baseline
    let start = Instant::now();
    for _ in 0..iterations {
        // Empty loop
        std::hint::black_box(());
    }
    let baseline = start.elapsed().as_nanos() as f64 / iterations as f64;
    println!("Empty loop baseline: {:.1} ns/iter", baseline);

    // Compare with std::thread::scope
    println!("\nComparing with std::thread::scope:");
    for &n_chunks in &[8, 64] {
        let start = Instant::now();
        for _ in 0..iterations {
            std::thread::scope(|s| {
                for _ in 0..n_chunks.min(n_threads) {
                    s.spawn(|| std::hint::black_box(()));
                }
            });
        }
        let elapsed = start.elapsed();
        let per_call = elapsed.as_nanos() as f64 / iterations as f64;
        println!(
            "scope n_threads={}: {:.1} ns/call",
            n_chunks.min(n_threads),
            per_call
        );
    }
}

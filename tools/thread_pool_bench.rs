// Benchmark thread pool overhead
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

fn main() {
    let reps = 1000;
    let n_threads = 8;

    // Test thread pool overhead (simulated)
    // Use work stealing pattern
    let counter = AtomicUsize::new(0);
    let total_work = 1536;

    let start = Instant::now();
    for _ in 0..reps {
        counter.store(0, Ordering::Relaxed);
        std::thread::scope(|s| {
            for _ in 0..n_threads {
                s.spawn(|| {
                    while counter.fetch_add(1, Ordering::Relaxed) < total_work {
                        // Simulate tiny work
                        std::hint::spin_loop();
                    }
                });
            }
        });
    }
    let time = start.elapsed().as_secs_f64() / reps as f64 * 1e6;
    println!("Thread pool dispatch (work stealing): {:.2} us", time);

    // Test std::thread::scope overhead
    let start = Instant::now();
    for _ in 0..reps {
        std::thread::scope(|s| {
            for _ in 0..n_threads {
                s.spawn(|| {
                    // Empty work
                });
            }
        });
    }
    let time_scope = start.elapsed().as_secs_f64() / reps as f64 * 1e6;
    println!("Empty scope spawn: {:.2} us", time_scope);
}

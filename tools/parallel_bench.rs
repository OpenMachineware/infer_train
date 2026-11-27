// Benchmark parallel execution strategies
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

static BLACKHOLE: AtomicU64 = AtomicU64::new(0);

fn main() {
    let n_tasks = 10000; // More tasks
    let n_threads = 4;
    let n_iters = 50;
    let work_size = 10000; // More work per task

    println!("Tasks: {}, Work per task: {}", n_tasks, work_size);

    // Warmup thread pool using parallel_fixed
    infer_train::backend::thread_pool::parallel_fixed(
        n_tasks,
        n_threads,
        &|start, end, _tid| {
            let mut sum = 0u64;
            for _i in start..end {
                for j in 0..work_size {
                    sum = sum.wrapping_add(j);
                }
            }
            BLACKHOLE.fetch_add(sum, Ordering::Relaxed);
        },
    );

    // Test parallel_fixed
    let start = Instant::now();
    for _ in 0..n_iters {
        infer_train::backend::thread_pool::parallel_fixed(
            n_tasks,
            n_threads,
            &|start, end, _tid| {
                let mut sum = 0u64;
                for _i in start..end {
                    for j in 0..work_size {
                        sum = sum.wrapping_add(j);
                    }
                }
                BLACKHOLE.fetch_add(sum, Ordering::Relaxed);
            },
        );
    }
    let fixed_time = start.elapsed() / n_iters;
    println!("parallel_fixed: {:?}", fixed_time);

    // Test std::thread::scope directly
    let start = Instant::now();
    for _ in 0..n_iters {
        std::thread::scope(|s| {
            let chunk_size = (n_tasks + n_threads - 1) / n_threads;
            for tid in 0..n_threads {
                s.spawn(move || {
                    let start = tid * chunk_size;
                    let end = (start + chunk_size).min(n_tasks);
                    let mut sum = 0u64;
                    for _i in start..end {
                        for j in 0..work_size {
                            sum = sum.wrapping_add(j);
                        }
                    }
                    BLACKHOLE.fetch_add(sum, Ordering::Relaxed);
                });
            }
        });
    }
    let scope_time = start.elapsed() / n_iters;
    println!("std::thread::scope: {:?}", scope_time);

    // Compare with sequential
    let start = Instant::now();
    for _ in 0..n_iters {
        for _i in 0..n_tasks {
            let mut sum = 0u64;
            for j in 0..work_size {
                sum = sum.wrapping_add(j);
            }
            BLACKHOLE.store(sum, Ordering::Relaxed);
        }
    }
    let seq_time = start.elapsed() / n_iters;
    println!("Sequential: {:?}", seq_time);

    println!("\nSpeedup vs sequential:");
    println!(
        "parallel_fixed: {:.2}x",
        seq_time.as_secs_f64() / fixed_time.as_secs_f64()
    );
    println!(
        "std::thread::scope: {:.2}x",
        seq_time.as_secs_f64() / scope_time.as_secs_f64()
    );

    // Prevent blackhole from being optimized out
    println!("Blackhole: {}", BLACKHOLE.load(Ordering::Relaxed));
}

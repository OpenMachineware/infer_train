// Test prefetch effectiveness
// Note: This tool requires nightly Rust for stdarch_aarch64_prefetch
// Run with: cargo +nightly run --release --bin prefetch_test

// #![cfg_attr(target_arch = "aarch64", feature(stdarch_aarch64_prefetch))]

use std::time::Instant;

// #[cfg(target_arch = "aarch64")]
// use std::arch::aarch64::_prefetch;

fn main() {
    let size = 1024 * 1024 * 100; // 100MB
    let data: Vec<u8> = vec![0; size];

    // Test sequential access without prefetch
    let start = Instant::now();
    let mut sum = 0u64;
    for i in 0..size / 64 {
        sum += data[i * 64] as u64;
        std::hint::black_box(&sum);
    }
    let time_no_prefetch = start.elapsed().as_micros();

    // Test sequential access with prefetch
    let start = Instant::now();
    sum = 0;
    for i in 0..size / 64 {
        #[cfg(target_arch = "aarch64")]
        #[cfg(feature = "stdarch_aarch64_prefetch")]
        unsafe {
            _prefetch::<0, 3>(data.as_ptr().add((i + 8) * 64) as *const i8);
        }
        sum += data[i * 64] as u64;
        std::hint::black_box(&sum);
    }
    let time_prefetch = start.elapsed().as_micros();

    println!("Without prefetch: {} us", time_no_prefetch);
    println!("With prefetch: {} us", time_prefetch);
    println!(
        "Improvement: {:.1}%",
        (time_no_prefetch - time_prefetch) as f64 / time_no_prefetch as f64
            * 100.0
    );

    if sum > 1000000000000000000u64 {
        println!("{}", sum);
    }
}

// Benchmark arena allocation overhead
use std::time::Instant;

fn main() {
    let hidden_size = 1536;
    let reps = 10000;

    // Test Vec::from_elem
    let start = Instant::now();
    for _ in 0..reps {
        let v: Vec<f32> = vec![0.0; hidden_size];
        std::hint::black_box(&v);
    }
    let time_vec = start.elapsed().as_secs_f64() / reps as f64 * 1e6;
    println!("vec![0.0; 1536]: {:.2} us", time_vec);

    // Test Arena allocator (simulated)
    // Arena just bumps a pointer, so it should be very fast
    let mut arena_buf: Vec<f32> = vec![0.0; 1024 * 1024]; // 1M f32s
    let mut arena_offset = 0usize;

    let start = Instant::now();
    for _ in 0..reps {
        // Arena-style allocation: just bump pointer
        let ptr = arena_buf[arena_offset..][..hidden_size].as_mut_ptr();
        arena_offset += hidden_size;
        if arena_offset + hidden_size > arena_buf.len() {
            arena_offset = 0;
        }
        std::hint::black_box(ptr);
    }
    let time_arena = start.elapsed().as_secs_f64() / reps as f64 * 1e6;
    println!("arena alloc (bump ptr): {:.2} us", time_arena);

    // Test zeroing time
    let start = Instant::now();
    for _ in 0..reps {
        let slice = &mut arena_buf[..hidden_size];
        slice.fill(0.0);
        std::hint::black_box(slice);
    }
    let time_zero = start.elapsed().as_secs_f64() / reps as f64 * 1e6;
    println!("zeroing 1536 f32s: {:.2} us", time_zero);
}

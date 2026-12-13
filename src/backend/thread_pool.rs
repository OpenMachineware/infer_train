// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

// High-performance parallel execution for CPU inference
// Based on reference implementation's thread allocation strategy
// Allow unused code that may be used in future optimizations
#![allow(dead_code)]

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

/// Get number of available CPU cores
fn num_cpus() -> usize {
    thread::available_parallelism().map(|p| p.get()).unwrap_or(1)
}

/// Get number of performance cores on Apple Silicon
/// Uses hw.perflevel0.physicalcpu sysctl (same as reference implementation)
#[cfg(target_os = "macos")]
fn num_perf_cores() -> Option<usize> {
    use std::ffi::CStr;
    let name =
        CStr::from_bytes_with_nul(b"hw.perflevel0.physicalcpu\0").ok()?;
    let mut num_cores: i32 = 0;
    let mut len = std::mem::size_of::<i32>();
    let result = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            &mut num_cores as *mut _ as *mut libc::c_void,
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if result == 0 && num_cores > 0 { Some(num_cores as usize) } else { None }
}

#[cfg(not(target_os = "macos"))]
fn num_perf_cores() -> Option<usize> {
    None
}

/// Get optimal thread count for inference
/// Matches reference implementation's strategy:
/// - If user sets INFER_N_THREADS, use that
/// - On Apple Silicon, use number of performance cores (hw.perflevel0.physicalcpu)
/// - Otherwise, use half of logical cores (default fallback)
pub fn optimal_threads() -> usize {
    if let Ok(n) = std::env::var("INFER_N_THREADS") {
        if let Ok(n) = n.parse::<usize>() {
            return n;
        }
    }

    // On Apple Silicon, use performance cores only
    // This matches reference implementation's behavior and avoids memory bandwidth contention
    if let Some(n) = num_perf_cores() {
        return n;
    }

    // Default fallback: half of logical cores
    let total = num_cpus();
    if total <= 4 { total } else { total / 2 }
}

/// GEMV/GEMM thread allocation strategy (reference implementation style)
/// Returns (n_threads, chunk_size, parallelize_rows)
///
/// # Arguments
/// * `nr0` - Output dimension (rows of result matrix)
/// * `nr1` - Batch dimension (columns of result matrix)
/// * `max_threads` - Maximum available threads
///
/// # Returns
/// * `n_threads` - Number of threads to use
/// * `chunk_size` - Size of each work chunk
/// * `parallelize_rows` - If true, parallelize across output dimension
///
/// Based on reference implementation's ggml_compute_forward_mul_mat strategy:
/// - nr0 > nr1: parallelize rows (decode: single token, many outputs)
/// - nr1 > nr0: parallelize batch (prefill: many tokens, few outputs)
/// - chunk_size adaptive: 64 for small dimension, 16 for large dimension
/// - For decode (nr1 == 1), limit threads to avoid cache thrashing
pub fn gemv_thread_strategy(
    nr0: usize,
    nr1: usize,
    max_threads: usize,
) -> (usize, usize, bool) {
    if max_threads <= 1 {
        return (1, 64, true);
    }

    // Determine parallelization dimension based on which is larger
    let parallelize_rows = nr0 > nr1;

    // Choose chunk size based on dimension size
    // reference implementation: if nr0 == 1 || nr1 == 1, use chunk_size = 64
    let chunk_size = if nr0 == 1 || nr1 == 1 { 64 } else { 16 };

    // Calculate number of chunks
    let n_chunks = if parallelize_rows {
        (nr0 + chunk_size - 1) / chunk_size
    } else {
        (nr1 + chunk_size - 1) / chunk_size
    };

    // For decode (nr1 == 1), limit threads to performance cores
    // M4 Max: 4 performance cores + 12 efficiency cores
    // Using all 16 threads causes cache thrashing and is slower
    let effective_max_threads = if nr1 == 1 {
        // Decode mode: limit to performance cores (4) or n_chunks, whichever is smaller
        // This matches reference implementation's behavior for small models
        max_threads.min(4).min(n_chunks)
    } else {
        // Prefill mode: use all threads
        max_threads
    };

    // reference implementation: if n_chunks < nth * 4, re-chunk by thread
    // This ensures enough work for work stealing
    let n_threads = if n_chunks < effective_max_threads * 4 {
        // Not enough chunks, reduce threads
        n_chunks.min(effective_max_threads)
    } else {
        effective_max_threads
    };

    (n_threads, chunk_size, parallelize_rows)
}

/// Shared state for thread pool
struct PoolState {
    n_chunks: AtomicUsize,
    work_fn: AtomicUsize,
    work_data: AtomicUsize,
    max_active: AtomicI32, // Maximum threads to participate (from max_threads param)
    // Generation counter for work dispatch (atomic for spin-wait)
    generation: AtomicUsize,
    shutdown: AtomicBool,
    // Condvar for long waits (protected by a dummy mutex for API compatibility)
    wait_mutex: Mutex<()>,
    wait_cvar: Condvar,
    counter: AtomicI32, // For work stealing: next chunk to process
    active: AtomicI32,
    done: AtomicBool,
    // Fixed distribution mode: each thread has its own range
    use_fixed: AtomicBool, // If true, use fixed distribution instead of work stealing
}

/// Persistent thread pool (reference implementation style)
pub struct ThreadPool {
    n_threads: usize, // Total threads in pool
    threads: Vec<JoinHandle<()>>,
    state: Arc<PoolState>,
}

impl ThreadPool {
    pub fn new(n_threads: usize) -> Self {
        let n_threads =
            if n_threads == 0 { num_cpus() } else { n_threads.min(num_cpus()) };

        let state = Arc::new(PoolState {
            n_chunks: AtomicUsize::new(0),
            work_fn: AtomicUsize::new(0),
            work_data: AtomicUsize::new(0),
            max_active: AtomicI32::new(n_threads as i32), // Default to all threads
            generation: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            wait_mutex: Mutex::new(()),
            wait_cvar: Condvar::new(),
            counter: AtomicI32::new(0),
            active: AtomicI32::new(0),
            done: AtomicBool::new(false),
            use_fixed: AtomicBool::new(false),
        });

        if n_threads <= 1 {
            return Self { n_threads: 1, threads: Vec::new(), state };
        }

        // Create n_threads - 1 worker threads (main thread is the nth thread)
        let n_workers = n_threads - 1;
        let mut threads = Vec::with_capacity(n_workers);

        for tid in 1..=n_workers {
            let s = state.clone();
            let handle = thread::spawn(move || {
                let mut my_gen = 0usize;
                let mut _spin_count = 0usize;
                // Track the last max_active to detect transitions
                let mut _last_max_active = i32::MAX;

                loop {
                    // Spin wait for new work or shutdown
                    // Keep spinning to avoid sleep/wakeup overhead during graph execution
                    while s.generation.load(Ordering::Acquire) == my_gen
                        && !s.shutdown.load(Ordering::Acquire)
                    {
                        std::hint::spin_loop();
                    }

                    _spin_count = 0; // Reset when waking up

                    if s.shutdown.load(Ordering::Acquire) {
                        return;
                    }

                    // New work available - update generation first
                    my_gen = s.generation.load(Ordering::Acquire);

                    // Check if this thread should participate
                    let max_active =
                        s.max_active.load(Ordering::Acquire) as usize;

                    // If excluded and max_active decreased, this thread goes to deep sleep
                    // This handles prefill -> decode transition
                    if tid >= max_active {
                        // This thread is not needed - skip this work and wait for next
                        // The generation already changed, so just continue to next iteration
                        // which will go back to spin-wait
                        continue;
                    }

                    let n_chunks = s.n_chunks.load(Ordering::Acquire);
                    let work_fn: unsafe fn(usize, usize, *const u8) = unsafe {
                        std::mem::transmute(s.work_fn.load(Ordering::Acquire))
                    };
                    let work_data =
                        s.work_data.load(Ordering::Acquire) as *const u8;

                    // Check if using fixed distribution or work stealing
                    if s.use_fixed.load(Ordering::Acquire) {
                        // Fixed distribution: each thread processes a fixed range
                        let chunk_size =
                            (n_chunks + max_active - 1) / max_active;
                        let start = tid * chunk_size;
                        let end = (start + chunk_size).min(n_chunks);
                        for chunk in start..end {
                            unsafe { work_fn(chunk, tid, work_data) };
                        }
                    } else {
                        // Work stealing (reference implementation style)
                        // Each thread starts from its own chunk to reduce initial contention
                        let mut current_chunk = tid; // Start from own thread ID
                        while current_chunk < n_chunks {
                            unsafe { work_fn(current_chunk, tid, work_data) };
                            // After processing initial chunk, do work stealing
                            if max_active >= n_chunks {
                                // No need for work stealing if threads >= chunks
                                break;
                            }
                            current_chunk =
                                s.counter.fetch_add(1, Ordering::Relaxed)
                                    as usize;
                        }
                    }

                    // Decrement active and signal done if last thread
                    if s.active.fetch_sub(1, Ordering::AcqRel) == 1 {
                        s.done.store(true, Ordering::Release);
                    }
                }
            });
            threads.push(handle);
        }

        Self { n_threads, threads, state }
    }

    /// Execute work in parallel with specified max threads
    /// Uses fixed distribution when n_chunks < max_threads * 4 (reference implementation strategy)
    pub unsafe fn execute_with_max(
        &self,
        n_chunks: usize,
        max_threads: usize,
        work_fn: unsafe fn(usize, usize, *const u8),
        work_data: *const u8,
    ) {
        // Early exit for empty work
        if n_chunks == 0 {
            return;
        }

        // Single-thread fast path: if max_threads <= 1, execute directly
        // This avoids waking all worker threads when only main thread is needed
        if max_threads <= 1 || self.n_threads <= 1 {
            for chunk in 0..n_chunks {
                unsafe { work_fn(chunk, 0, work_data) };
            }
            return;
        }

        // Clamp max_threads to pool size
        let max_threads = max_threads.min(self.n_threads);

        // Get current generation
        let cur_gen = self.state.generation.load(Ordering::Relaxed);
        let new_gen = cur_gen.wrapping_add(1);

        // reference implementation: use fixed distribution when n_chunks < nth * 4
        // This avoids atomic overhead when there are too few chunks
        let use_fixed = n_chunks < max_threads * 4;

        // Store work parameters BEFORE updating generation (release semantics)
        // This ensures workers see the parameters when they see the new generation
        // Initialize counter to max_threads so work stealing starts from there
        // (each thread first processes chunk=tid, then steals from counter)
        self.state.counter.store(max_threads as i32, Ordering::Relaxed);
        self.state.max_active.store(max_threads as i32, Ordering::Relaxed);
        self.state.n_chunks.store(n_chunks, Ordering::Relaxed);
        self.state.work_fn.store(work_fn as usize, Ordering::Relaxed);
        self.state.work_data.store(work_data as usize, Ordering::Relaxed);
        // active = max_threads (number of threads that will participate)
        self.state.active.store(max_threads as i32, Ordering::Relaxed);
        // Use atomic flag instead of mutex for completion signal
        self.state.done.store(false, Ordering::Relaxed);
        self.state.use_fixed.store(use_fixed, Ordering::Relaxed);

        // Now update generation to signal workers (release ensures params are visible)
        self.state.generation.store(new_gen, Ordering::Release);

        // Wake all workers (notify condvar for threads that fell back to sleep)
        self.state.wait_cvar.notify_all();

        // Main thread works too (tid = 0) if max_threads >= 1
        // reference implementation optimization: each thread starts from its own chunk to reduce
        // initial cache contention
        if max_threads >= 1 {
            if use_fixed {
                // Fixed distribution for main thread
                let chunk_size = (n_chunks + max_threads - 1) / max_threads;
                let start = 0;
                let end = chunk_size.min(n_chunks);
                for chunk in start..end {
                    unsafe { work_fn(chunk, 0, work_data) };
                }
            } else {
                // Work stealing for main thread (starts from chunk 0)
                // Main thread starts from chunk 0, workers start from their tid
                let mut current_chunk = 0usize; // Main thread starts at chunk 0
                while current_chunk < n_chunks {
                    unsafe { work_fn(current_chunk, 0, work_data) };
                    // After processing initial chunk, do work stealing
                    if max_threads >= n_chunks {
                        // No need for work stealing if threads >= chunks
                        break;
                    }
                    current_chunk =
                        self.state.counter.fetch_add(1, Ordering::Relaxed)
                            as usize;
                }
            }
        }

        // Main thread done, decrement active and signal done if last
        if self.state.active.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.state.done.store(true, Ordering::Release);
        }

        // Spin wait for completion (like reference implementation) - avoid mutex/condvar overhead
        while !self.state.done.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
    }

    /// Execute work in parallel using all threads
    pub unsafe fn execute(
        &self,
        n_chunks: usize,
        work_fn: unsafe fn(usize, usize, *const u8),
        work_data: *const u8,
    ) {
        unsafe {
            self.execute_with_max(n_chunks, self.n_threads, work_fn, work_data)
        }
    }

    pub fn num_threads(&self) -> usize {
        self.n_threads
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        // Set shutdown flag
        self.state.shutdown.store(true, Ordering::Relaxed);
        // Wake all workers
        self.state.wait_cvar.notify_all();
        for h in self.threads.drain(..) {
            let _ = h.join();
        }
    }
}

/// Global thread pool
/// Uses optimal_threads() to respect INFER_N_THREADS environment variable
static GLOBAL_POOL: once_cell::sync::Lazy<ThreadPool> =
    once_cell::sync::Lazy::new(|| ThreadPool::new(optimal_threads()));

/// Parallel execution with max_threads support
pub unsafe fn parallel_stealing_raw(
    n_chunks: usize,
    max_threads: usize,
    work_fn: unsafe fn(usize, usize, *const u8),
    work_data: *const u8,
) {
    unsafe {
        GLOBAL_POOL.execute_with_max(n_chunks, max_threads, work_fn, work_data)
    }
}

/// Fixed distribution parallel (for compatibility)
pub fn parallel_fixed<F>(n_chunks: usize, n_threads: usize, f: &F)
where
    F: Fn(usize, usize, usize) + Send + Sync,
{
    if n_chunks == 0 {
        return;
    }
    let n_threads =
        if n_threads == 0 { num_cpus() } else { n_threads.min(num_cpus()) };
    if n_threads <= 1 {
        f(0, n_chunks, 0);
        return;
    }

    let chunk_size = (n_chunks + n_threads - 1) / n_threads;
    thread::scope(|s| {
        for tid in 0..n_threads {
            s.spawn(move || {
                let start = tid * chunk_size;
                let end = (start + chunk_size).min(n_chunks);
                if start < n_chunks {
                    f(start, end, tid);
                }
            });
        }
    });
}

/// Fixed distribution parallel with raw function pointer
/// Uses std::thread::scope to create threads on demand, avoiding global pool contention
pub unsafe fn parallel_fixed_raw(
    n_chunks: usize,
    n_threads: usize,
    work_fn: unsafe fn(usize, usize, usize, usize),
    work_data: usize,
) {
    if n_chunks == 0 {
        return;
    }
    let n_threads =
        if n_threads == 0 { num_cpus() } else { n_threads.min(num_cpus()) };
    if n_threads <= 1 {
        for chunk in 0..n_chunks {
            unsafe { work_fn(chunk, chunk + 1, 0, work_data) };
        }
        return;
    }

    let chunk_size = (n_chunks + n_threads - 1) / n_threads;
    std::thread::scope(|s| {
        for tid in 0..n_threads {
            let start = tid * chunk_size;
            let end = (start + chunk_size).min(n_chunks);
            if start < n_chunks {
                s.spawn(move || {
                    for chunk in start..end {
                        unsafe { work_fn(chunk, chunk + 1, tid, work_data) };
                    }
                });
            }
        }
    });
}

/// Spin barrier
#[repr(C, align(64))]
pub struct SpinBarrier {
    n_threads: usize,
    counter: AtomicI32,
    generation: AtomicI32,
}

impl SpinBarrier {
    pub fn new(n_threads: usize) -> Self {
        Self {
            n_threads,
            counter: AtomicI32::new(0),
            generation: AtomicI32::new(0),
        }
    }

    pub fn wait(&self) {
        if self.n_threads <= 1 {
            return;
        }
        let cur_gen = self.generation.load(Ordering::Relaxed);
        let count = self.counter.fetch_add(1, Ordering::SeqCst);
        if count == (self.n_threads - 1) as i32 {
            self.counter.store(0, Ordering::Relaxed);
            self.generation.fetch_add(1, Ordering::SeqCst);
        } else {
            while self.generation.load(Ordering::Relaxed) == cur_gen {
                std::hint::spin_loop();
            }
        }
    }
}

/// Graph operation for parallel execution
/// Uses usize for pointers to be Send + Sync
#[repr(C)]
pub struct GraphOp {
    pub n_chunks: usize,
    pub work_fn: unsafe fn(usize, usize, usize),
    pub work_data: usize, // Stored as usize for Send + Sync
}

impl GraphOp {
    pub fn new(
        n_chunks: usize,
        work_fn: unsafe fn(usize, usize, *const u8),
        work_data: *const u8,
    ) -> Self {
        Self {
            n_chunks,
            work_fn: unsafe { std::mem::transmute(work_fn) },
            work_data: work_data as usize,
        }
    }
}

/// Graph executor: runs a sequence of operations with barrier synchronization
/// All threads execute each operation in parallel, then synchronize before moving to next
/// This eliminates per-operation thread pool synchronization overhead
pub struct GraphExecutor {
    n_threads: usize,
    barrier: SpinBarrier,
}

impl GraphExecutor {
    pub fn new(n_threads: usize) -> Self {
        let n_threads =
            if n_threads == 0 { num_cpus() } else { n_threads.min(num_cpus()) };
        Self { n_threads, barrier: SpinBarrier::new(n_threads) }
    }

    /// Execute a sequence of operations with barrier synchronization
    /// Each operation is executed in parallel by all threads
    /// Operations must be independent (no data dependencies within an operation)
    #[inline]
    pub unsafe fn execute(&self, ops: &[GraphOp]) {
        if self.n_threads <= 1 {
            // Single-threaded: just execute sequentially
            for op in ops {
                for chunk in 0..op.n_chunks {
                    (op.work_fn)(chunk, 0, op.work_data);
                }
            }
            return;
        }

        // Multi-threaded: use scoped threads with barrier
        // Each thread executes the same operation sequence, synchronized by barrier
        // This matches reference implementation's graph execution pattern
        execute_graph_with_barrier(ops, self.n_threads, &self.barrier);
    }

    pub fn num_threads(&self) -> usize {
        self.n_threads
    }
}

/// Execute graph operations with barrier synchronization (internal function)
/// Uses global thread pool for low overhead
pub unsafe fn execute_graph_with_barrier(
    ops: &[GraphOp],
    n_threads: usize,
    barrier: &SpinBarrier,
) {
    if ops.is_empty() || n_threads <= 1 {
        // Single-threaded: just execute sequentially
        for op in ops {
            for chunk in 0..op.n_chunks {
                (op.work_fn)(chunk, 0, op.work_data);
            }
        }
        return;
    }

    // Pre-create counters for each op (shared across threads for work stealing)
    // Use Box to ensure stable address
    let counters: Box<Vec<std::sync::atomic::AtomicUsize>> = Box::new(
        ops.iter().map(|_| std::sync::atomic::AtomicUsize::new(0)).collect(),
    );

    // Graph work structure for passing to work function
    #[repr(C)]
    struct GraphWork {
        ops_ptr: *const GraphOp,
        n_ops: usize,
        counters_ptr: *const std::sync::atomic::AtomicUsize,
        barrier_ptr: *const SpinBarrier,
        n_threads: usize,
    }

    unsafe fn graph_work_fn(_chunk_idx: usize, tid: usize, data: *const u8) {
        let work = &*(data as *const GraphWork);
        let ops = std::slice::from_raw_parts(work.ops_ptr, work.n_ops);
        let counters =
            std::slice::from_raw_parts(work.counters_ptr, work.n_ops);
        let barrier = &*work.barrier_ptr;

        // Each thread processes all ops with barrier synchronization
        for (op_idx, op) in ops.iter().enumerate() {
            let counter = &counters[op_idx];
            // Work stealing within this op
            loop {
                let chunk = counter.fetch_add(1, Ordering::Relaxed);
                if chunk >= op.n_chunks {
                    break;
                }
                (op.work_fn)(chunk, tid, op.work_data);
            }
            // Barrier: wait for all threads to finish this op
            barrier.wait();
        }
    }

    let work = GraphWork {
        ops_ptr: ops.as_ptr(),
        n_ops: ops.len(),
        counters_ptr: counters.as_ptr(),
        barrier_ptr: barrier,
        n_threads,
    };

    // We need to wake up all n_threads workers
    // Each thread will process all ops internally with barriers
    // Use n_threads as n_chunks so each thread wakes up once
    GLOBAL_POOL.execute_with_max(
        n_threads, // Number of "chunks" = number of threads
        n_threads,
        graph_work_fn,
        &work as *const _ as *const u8,
    );
}

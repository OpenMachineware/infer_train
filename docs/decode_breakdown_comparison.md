# Decode Performance Breakdown Comparison

## Our Implementation (DeepSeek-R1-Distill-Qwen-1.5B-Q5_K_M)

### Current Status (Thread Pool Optimized)

**Decode throughput: 44.3 t/s (22.6 ms/token)**

### Per-Layer Breakdown (average per layer per token)

| Operation | Time (us) | % of layer | Notes |
|-----------|-----------|------------|-------|
| GEMV Q/K/V | 52 | 7.8% | Single sync for mixed Q5_K + Q6_K |
| GEMV O | 41 | 6.1% | Single GEMV |
| GEMV Gate | 346 | 51.6% | Gate projection (8960 output) |
| GEMV Down | 180 | 26.9% | Down projection |
| **Total GEMV** | **619** | **92.4%** | - |
| Other | 51 | 7.6% | RMS norm, RoPE, flash attention, SwiGLU |
| **Total per layer** | **670** | **100%** | - |

### Memory Bandwidth

- Weight bytes per token: 710.1 MB
- Time per token: 22.6 ms
- Achieved bandwidth: **31.5 GB/s**
- Utilization: **7.9%** of 400 GB/s theoretical

## Performance Comparison

| Implementation | Throughput | Bandwidth | Notes |
|----------------|------------|-----------|-------|
| Our (before thread fix) | 18 t/s | 12.8 GB/s | Thread pool used all cores |
| **Our (after thread fix)** | **44.3 t/s** | **31.5 GB/s** | Performance cores only |
| **llama.cpp** | **57 t/s** | ~40 GB/s | Reference implementation |

## Key Optimization: Thread Pool Configuration

The critical fix was using only performance cores (8 on M4 Max) instead of all cores (10 including efficiency cores).

```rust
// Get optimal thread count for inference
// Defaults to performance cores only
pub fn optimal_threads() -> usize {
    if let Ok(n) = std::env::var("INFER_N_THREADS") {
        if let Ok(n) = n.parse::<usize>() {
            return n;
        }
    }
    performance_cores() // 8 on M4 Max, not 10
}
```

## Remaining Performance Gap (~23%)

The gap between our 44.3 t/s and llama.cpp's 57 t/s could be due to:

1. **GEMV kernel micro-optimizations**: llama.cpp may have subtle optimizations
2. **Memory access patterns**: Cache behavior differences
3. **Compiler optimizations**: Rust vs C compiler differences
4. **Function call overhead**: Our Rust dispatch might have slight overhead

## Synchronization Comparison

| Implementation | Sync per Layer | Q/K/V | Gate/Up/Down |
|----------------|----------------|-------|--------------|
| Individual GEMV | 7 | 3 (Q, K, V) | 3 (Gate, Up, Down) |
| Grouped by type | 4 | 2 (Q/K batch + V) | 2 (Gate/Up batch + Down) |
| **Function pointer** | **3** | **1** (mixed Q5_K + Q6_K) | 2 (Gate/Up batch + Down) |
| llama.cpp | 1 | 1 (entire layer) | N/A (graph execution) |

## Key Implementation: Function Pointer Dispatch (like llama.cpp)

```rust
// GemvOp includes quant_type and pre-computed vec_dot function
pub struct GemvOp {
    pub weights: *const u8,
    pub input: *const u8,
    pub output: *mut f32,
    pub out_features: usize,
    pub row_stride: usize,
    pub nb: usize,
    pub quant_type: QuantType,
    pub vec_dot_fn: VecDotFn,  // Pre-computed function pointer
}

// Unified batch execution for all quantization types
pub unsafe fn gemv_batch(ops: &[GemvOp], max_threads: usize) {
    for op in ops {
        let vec_dot = op.vec_dot_fn;  // Per-op function dispatch
        for i in 0..op.out_features {
            *op.output.add(i) = vec_dot(row_ptr, op.input, op.nb);
        }
    }
}
```

This matches llama.cpp's `type_traits_cpu[type].vec_dot` pattern, enabling single synchronization for mixed quantization types.

## Analysis

### What Worked

1. **Thread pool optimization**: Using performance cores only improved performance by 2.5x
2. **Batch GEMV**: Reduced synchronization overhead from 7 to 3 per layer
3. **Function pointer dispatch**: Enabled mixed quantization types in single batch

### What Didn't Help

1. **Prefetch**: Adding prefetch didn't significantly improve performance
2. **More threads**: Using all 10 cores was slower than using 8 performance cores
3. **K-extent optimization**: Not suitable for ARM NEON (llama.cpp doesn't use it)

### Next Steps

1. **Investigate remaining 23% gap**: Profile GEMV kernel in detail
2. **Consider kernel fusion**: Combine operations like llama.cpp
3. **Try different compilers**: Compare rustc vs clang optimization

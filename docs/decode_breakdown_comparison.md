# Decode Performance Breakdown Comparison

## Our Implementation (Qwen1.5-1.5B-Q5_K)

### Optimal Configuration: 4 threads

**Decode throughput: 18.6 t/s (53.8 ms/token)**

### Per-Layer Breakdown (average per layer per token)

| Operation | Time (us) | % of layer | Bandwidth |
|-----------|-----------|------------|-----------|
| GEMV Q/K/V | 188 | 7.4% | 18.8 GB/s |
| GEMV O | 133 | 5.3% | 8.9 GB/s |
| GEMV Gate/Up/Down | 2145 | 84.7% | 9.6 GB/s |
| **Total GEMV** | **2466** | **97.4%** | **10.3 GB/s** |
| Other | 66 | 2.6% | - |
| **Total per layer** | **2532** | **100%** | **10.0 GB/s** |

### Memory Bandwidth

- Weight bytes per token: 710.1 MB
- Time per token: 53.8 ms (4 threads)
- Achieved bandwidth: **13.2 GB/s**
- Utilization: **3.3%** of 400 GB/s theoretical

## Thread Count Comparison

| Threads | Throughput | Bandwidth | Notes |
|---------|------------|-----------|-------|
| 1 | 11.2 t/s | 8.0 GB/s | Baseline |
| **4** | **18.6 t/s** | **13.2 GB/s** | **Optimal** |
| 8 | 16.1 t/s | 11.4 GB/s | Over-saturated |
| 16 | 13.5 t/s | 9.6 GB/s | Thread contention |

## llama.cpp Target

**Expected decode throughput: ~50 t/s for 1.5B model**

- Target bandwidth: ~31 GB/s (8% of theoretical)

## Comparison

| Metric | Ours (4 threads) | llama.cpp | Ratio |
|--------|------------------|-----------|-------|
| Decode throughput | 18.6 t/s | ~50 t/s | 2.7x slower |
| Time per token | 53.8 ms | ~20 ms | 2.7x slower |
| GEMV bandwidth | 10.3 GB/s | ~31 GB/s | 3x lower |
| Memory utilization | 3.3% | ~8% | 2.4x lower |

## Analysis

### GEMV Performance by Size

From isolated GEMV tests:

| Matrix Size | 1 thread | 4 threads | 16 threads |
|-------------|----------|-----------|------------|
| 1536x1536 (attn) | 13.5 GB/s | 33.9 GB/s | 11.3 GB/s |
| 1536x8960 (ffn) | 14.9 GB/s | 14.0 GB/s | 28.6 GB/s |
| 4096x4096 (7B attn) | 6.5 GB/s | 39.5 GB/s | 7.0 GB/s |
| 4096x22016 (7B ffn) | 16.6 GB/s | 44.1 GB/s | 53.6 GB/s |

### Why 4 Threads is Optimal

1. **M4 Max architecture**: 4 performance cores + 12 efficiency cores
2. **Memory bandwidth saturation**: 4 threads saturate memory controller
3. **Thread contention**: More threads = more synchronization overhead

### Remaining Gap to llama.cpp

The 3x gap is due to:

1. **FFN GEMV bottleneck**: 9.6 GB/s vs expected 28+ GB/s
2. **Sequential GEMV calls**: Each GEMV has thread pool overhead
3. **No K-extent optimization**: Processing row-by-row without cache reuse

### Next Steps

1. **Batch multiple GEMVs**: Execute Q/K/V or Gate/Up/Down together
2. **Implement K-extent**: Follow llama.cpp's narrow path optimization
3. **Use persistent thread pool**: Reduce per-GEMV synchronization overhead

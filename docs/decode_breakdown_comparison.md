# Decode Performance Breakdown Comparison

## Our Implementation (Qwen1.5-1.5B-Q5_K, 16 threads)

**Decode throughput: 16.2 t/s (61.59 ms/token)**

### Per-Layer Breakdown (average per layer per token)

| Operation | Time (us) | % of layer |
|-----------|-----------|------------|
| GEMV Q/K/V | 683 | 32.9% |
| GEMV O | 168 | 8.1% |
| GEMV Gate/Up/Down | 1152 | 55.4% |
| **Total GEMV** | **2003** | **96.3%** |
| Other | 76 | 3.7% |
| **Total per layer** | **2079** | **100%** |

### Memory Bandwidth

- Weight bytes per token: 710.1 MB
- Time per token: 61.59 ms
- Achieved GEMV bandwidth: **12.7 GB/s**
- Total decode bandwidth: **11.5 GB/s**
- Utilization: **2.9%** of 400 GB/s theoretical

## llama.cpp Target

**Expected decode throughput: ~50 t/s for 1.5B model**

### Estimated bandwidth

- Target bandwidth: ~31 GB/s (8% of theoretical)

## Comparison

| Metric | Ours | llama.cpp | Ratio |
|--------|------|-----------|-------|
| Decode throughput | 16.2 t/s | ~50 t/s | 3x slower |
| Time per token | 61.59 ms | ~20 ms | 3x slower |
| GEMV bandwidth | 12.7 GB/s | ~31 GB/s | **2.4x lower** |
| Memory utilization | 2.9% | ~8% | 2.8x lower |

## Analysis

### GEMV Performance by Size

From our isolated GEMV tests:

| Matrix Size | n_threads=1 | n_threads=16 |
|-------------|-------------|--------------|
| 1536x1536 (attn) | 10.7 GB/s | 6.6 GB/s |
| 1536x8960 (ffn) | 11.5 GB/s | 103.6 GB/s |
| 4096x4096 (7B attn) | 12.7 GB/s | 108.3 GB/s |
| 4096x22016 (7B ffn) | 18.1 GB/s | 100.2 GB/s |

**Key finding**: Large matrices achieve 100+ GB/s, but small matrices (1.5B attention) only achieve 6-10 GB/s.

### Why the Gap?

1. **Small matrix problem**: 1.5B attention (1536x1536) is too small for effective multi-threading
2. **No K-extent optimization**: We process row-by-row without cache reuse
3. **Thread pool overhead**: For small matrices, synchronization overhead dominates

### llama.cpp's Approach

llama.cpp uses K-extent optimization for narrow path (nrows <= 16):
- **K-extent calculation**: `31KB / (16 + rows)` elements
- **Cache reuse**: Load weight chunks into L1, compute multiple rows
- **Tiled processing**: Process K dimension in 256-element chunks

### Next Steps

1. Implement K-extent optimization following llama.cpp's approach
2. Optimize thread pool for small GEMVs
3. Consider batching multiple small GEMVs (Q/K/V) together

# Decode Performance Breakdown Comparison

## Our Implementation (Qwen3-0.6B, 8 threads)

**Decode throughput: 47.7 t/s (20.97 ms/token)**

### Per-Layer Breakdown (average per layer)

| Operation | Time (us) | % of layer |
|-----------|-----------|------------|
| GEMV Q    | 1730      | 15.9%      |
| GEMV K    | 1111      | 10.2%      |
| GEMV V    | 943       | 8.7%       |
| GEMV O    | 1457      | 13.4%      |
| GEMV Gate | 1436      | 13.2%      |
| GEMV Up   | 1410      | 13.0%      |
| GEMV Down | 1875      | 17.2%      |
| **Total GEMV** | **9962** | **91.6%** |
| Other     | 919       | 8.4%       |
| **Total per layer** | **10881** | **100%** |

### Memory Bandwidth

- Weight bytes per token: 190.8 MB
- Achieved bandwidth: **0.6 GB/s**
- Utilization: **0.1%** of 400 GB/s theoretical

## llama.cpp (Qwen3-0.6B, 8 threads)

**Decode throughput: 163.3 t/s (6.12 ms/token)**

### Estimated per-layer breakdown

Based on llama.cpp achieving 163.3 t/s:
- Total time per token: ~6.12 ms
- Per layer time: ~219 us (6.12 ms / 28 layers)

**If GEMV is 91.6% of time:**
- GEMV time per layer: ~200 us

### Comparison

| Metric | Ours | llama.cpp | Ratio |
|--------|------|-----------|-------|
| Decode throughput | 47.7 t/s | 163.3 t/s | 3.4x slower |
| Time per token | 20.97 ms | 6.12 ms | 3.4x slower |
| GEMV per layer | 9962 us | ~200 us | **50x slower** |
| Memory bandwidth | 0.6 GB/s | ~31 GB/s | 52x lower |

## Key Insight

**Our GEMV is 50x slower per layer than llama.cpp!**

This is not a matter of GEMV kernel performance (our vec_dot is within 8% of llama.cpp).
The issue is how the GEMV is being used.

## llama.cpp's Approach (from memory)

llama.cpp uses K-extent optimization for decode (n_src1 <= 16):
- Loads weight chunks into L1 cache
- Computes multiple output rows from each weight load
- Maximizes cache reuse

Our current approach:
- Processes each output row independently
- Weights are reloaded for each row
- Poor cache utilization

## Next Step

Study llama.cpp's K-extent implementation and integrate it into our GEMV.

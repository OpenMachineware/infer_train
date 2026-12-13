# llama.cpp GEMM/GEMV 调度策略分析

## 核心发现：路径选择是动态判断，不是写死

### 参考实现的路径选择逻辑

```c
// ggml-cpu.c: ggml_compute_forward_mul_mat()

// 1. 尝试 Tiled 路径 (ARM 上禁用，只支持 x86 AVX)
if (ggml_compute_forward_mul_mat_tiled(params, dst)) {
    return;
}

// 2. 尝试 Repack 路径 (需要 F32 输入)
// extra_buffer_type::supports_op() 判断：
if (权重在 repack buffer && 输入是 F32) {
    → ggml_gemv_q5_K_8x4_q8_K() // interleaved GEMV
}

// 3. 尝试 llamafile_sgemm (支持 F32/F16/BF16)
if (llamafile_sgemm(...)) {
    return;
}

// 4. 通用 vec_dot 路径
// 2D chunk 调度 + work stealing + vec_dot
```

### 路径条件汇总

| 路径 | 条件 | ARM 支持 | 输入类型 |
|------|------|----------|----------|
| Tiled | x86 AVX + n_tokens >= 8 | ❌ | 任意 |
| Repack | 权重在 repack buffer | ✅ | **F32** |
| llamafile_sgemm | 大矩阵 | ✅ | **F32/F16/BF16** |
| 通用 vec_dot | 其他 | ✅ | Q8_K |

### 关键代码

**Repack 路径条件** (`repack.cpp:5214-5226`):
```cpp
if (op->src[0]->buffer->buft == ggml_backend_cpu_repack_buffer_type()) {
    if (op->src[1]->type == GGML_TYPE_F32) {
        return true;  // F32 输入才能用
    }
    // Q8_0 被注释掉了，不支持
}
```

**Tiled 路径在 ARM 禁用** (`tiled.cpp:597-603`):
```cpp
#if !defined(__AVX512VNNI__) && !defined(__AVX2__) && !defined(__AVX__)
static bool ggml_tiled_supported(...) {
    return false;  // ARM 直接返回 false
}
#endif
```

**llamafile_sgemm ARM 支持** (`sgemm.cpp:4387-4394`):
```cpp
#elif defined(__ARM_NEON)
    if (n < 4) return false;
    tinyBLAS<4, float32x4_t, ...> tb{...};
    return tb.matmul(m, n);
```

## 已完成的修改

### 1. 路径选择改成动态判断 ✅

修改了 `gemm_dispatch.rs`，添加了：

- `InputType::F32` 输入类型支持
- `weights_repacked` 字段跟踪权重是否已重排
- 根据输入类型动态选择路径：

```rust
fn is_interleaved_faster_for_format(&self) -> bool {
    match self.weight_type {
        QuantType::Q4_K | QuantType::Q5_K => {
            match self.input_type {
                InputType::F32 => true,   // F32 输入可以用 interleaved
                InputType::Q8_0 => true,
                InputType::Q8_K => true,  // 虽然有缓存问题，但仍比标准快
            }
        }
        QuantType::Q6_K => {
            match self.input_type {
                InputType::F32 => self.weights_repacked, // 需要 repacked 权重
                _ => false,  // Q8_K/Q8_0 用标准路径更好
            }
        }
        // ...
    }
}
```

### 2. Decode K分块已启用 ✅

- `gemv_q5_k_transposed` 单线程路径现在使用 K分块
- K分块对 Q5_K decode 提升约 23% 性能
- Q6_K 不启用 K分块（实测反而慢 5%）

修改位置：`src/backend/arm/gemv.rs:151-159`

```rust
if !use_parallel {
    // Single-thread path: use K-extent for better L1 cache reuse
    crate::backend::arm::gemv_k_extent::gemv_q5k_q8k_k_extent(
        weight_data,
        row_stride,
        input,
        output,
        out_features,
    );
    return;
}
```

### 3. 待完成：F32 输入路径

- [ ] 参考实现用 F32 输入走 repack 路径
- [ ] 我们可能需要支持 F32 输入的 interleaved GEMM
- [ ] 实现权重重排 (repack) 功能

## 性能数据

### 当前性能 (8线程, M1 Max)

| 指标 | 数值 |
|------|------|
| Prefill (512 tokens) | 500 t/s |
| Decode only | 121 t/s |
| Decode after prefill | 51 t/s (KV cache 查找开销) |

### 线程扩展

| 线程数 | 时间 | 加速比 |
|--------|------|--------|
| 1 | 4.73s | 1.0x |
| 4 | 1.52s | 3.1x |
| 8 | 0.98s | 4.8x |

### K分块性能对比

| 格式 | 当前实现 | K分块 | 提升 |
|------|----------|-------|------|
| Q5_K | 47.4 GFLOPS | 58.4 GFLOPS | +23% |
| Q6_K | 53.3 GFLOPS | 50.6 GFLOPS | -5% |

## 缓存问题分析

### Interleaved GEMM 缓存效率

| 参数 | gate_up_proj | down_proj |
|------|--------------|-----------|
| Weight per chunk | 264 KB | 1540 KB |
| L1 cache | 192 KB | 192 KB |
| L1 miss rate | 27.6% | **87.6%** |
| 带宽效率 | 0.4% | 极低 |

**根本原因**: chunk 太大，权重无法在 L1 中驻留。

**解决方案**:
1. 减小 chunk_size 从 256 到 128（部分解决）
2. 使用 K分块优化 decode 路径（已实现）

## 通用调度算法（参考实现）

```c
// 1. Chunk 大小
chunk_size = 16;
if (nr0 == 1 || nr1 == 1) chunk_size = 64;

// 2. 自适应并行方向
if (nchunk0 * nchunk1 < nth * 4) {
    nchunk0 = nr0 > nr1 ? nth : 1;
    nchunk1 = nr0 > nr1 ? 1 : nth;
}

// 3. 工作窃取
while (current_chunk < nchunk0 * nchunk1) {
    process_chunk(...);
    current_chunk = atomic_fetch_add(&current_chunk, 1);
}
```

## 下一步行动

1. **F32 输入路径**: 实现类似 llama.cpp 的 repack 路径
2. **权重重排**: 实现 interleaved 权重重排功能
3. **进一步优化缓存**: 调整 interleaved GEMM 的 chunk 策略

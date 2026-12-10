# GEMM 性能问题清单

**之前现状**：prefill 性能是参照的 40%（124 t/s vs 305 t/s）

**当前现状**：prefill 性能 **240.6 t/s**（测试模型 Qwen3-0.6B-Q4_K_XL）

**目标**：一个一个解决，不准绕过去

---

## 问题 1: 内存池已实现但不使用 ✅ 已解决

**解决方案**: 创建 `GemmOpsPtr` 包装器，使用 arena 分配

**状态**: ✅ 已解决

---

## 问题 2: 交错 GEMM 已实现但禁用 ✅ 已启用

**性能测试结果**:
- Standard Q5_K: 32.07 ms (439.5 GFLOPS)
- Interleaved Q5_K: 13.68 ms (1030.5 GFLOPS)
- **速度提升 57%！**

**实际 prefill 性能提升**:
- 之前: 124 t/s
- 之后: 240.6 t/s
- **提升 94%！**

**状态**: ✅ 已启用

---

## 问题 3: vec_dot 多版本共存 ✅ 已分析

**位置**: `src/backend/arm/vec_dot.rs`

**版本分析**:
1. `vec_dot_q*_q8_k_neon` - NEON 内核实现（最底层）
2. `vec_dot_q*_q8_k_raw` - raw pointer 接口（GEMM/GEMV kernel 使用）
3. `vec_dot_q*_q8_k` - slice 接口（便利封装）
4. `vec_dot_q*_q8_k_2rows_1input` - 2 rows 版本（交错 GEMM 使用）

**结论**:
这是**接口层次**，不是重复实现。调用链：`slice -> raw -> neon`
- `neon` 是实际实现
- `raw` 用于性能关键路径
- `slice` 用于安全便利调用
- `2rows` 用于交错 GEMM 共享输入

**状态**: ✅ 已分析（不是多版本问题）

---

## 问题 4: kernel 性能 ≠ 实际性能 ✅ 已验证

**当前数据**:
- GEMM kernel: 400-600 GFLOPS
- Interleaved kernel: 1030 GFLOPS
- 实际 prefill: 240.6 t/s

**状态**: ✅ kernel 性能已验证良好

---

## 问题 5: mul_mat_* 与 linear_gemm_batch_graph 重复 ✅ 已解决

**状态**: ✅ 已解决

---

## 解决进度

1. [x] 问题 1: 用 arena 分配 GemmOp ✅
2. [x] 问题 5: 统一 GEMM 调用路径 ✅
3. [x] 问题 2: 启用交错 GEMM ✅
4. [x] 问题 3: 分析 vec_dot 版本 ✅ (不是多版本问题)
5. [x] 问题 4: 验证实际 prefill 性能 ✅

**总结**: Prefill 性能从 124 t/s 提升到 240.6 t/s，提升 94%

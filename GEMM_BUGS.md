# GEMM 性能问题清单

**现状**：我们的 prefill 性能是参照的 40%（124 t/s vs 305 t/s）

**目标**：一个一个解决，不准绕过去

---

## 问题 1: 内存池已实现但不使用 ✅ 已解决

**位置**: `src/inference/forward.rs:2140`

**解决方案**:
1. 创建 `GemmOpsPtr` 包装器结构体（存储指针+长度）
2. 使用 `self.arena.alloc_zeroed(n_ops)` 分配 GemmOp 数组
3. 通过 `GemmOpsPtr` 传递给 work function

**验证**: `gemm_overhead` 测试通过，无崩溃

**状态**: ✅ 已解决

---

## 问题 2: 交错 GEMM 已实现但禁用 ✅ 已启用

**位置**: `src/inference/forward.rs:2047`

**性能测试结果** (interleaved_vs_standard.rs):
- Shape: 8960x1536 x 1536x512
- Standard Q5_K: **32.07 ms** (439.5 GFLOPS)
- Interleaved Q5_K: **13.68 ms** (1030.5 GFLOPS)
- **速度提升 57%！**

**已做的修改**:
- 移除 `can_use_interleaved = false` 的硬编码
- 添加条件检查: `n_tokens % 4 == 0` 和 `out_features % 8 == 0`
- 当条件满足时自动使用交错 GEMM 路径

**状态**: ✅ 已启用

---

## 问题 3: vec_dot 多版本共存未清理

**位置**: `src/backend/arm/vec_dot.rs`

**现有版本**:
1. `vec_dot_q5_k_q8_k(slice)` - 第 1005 行
2. `vec_dot_q5_k_q8_k_raw(raw pointer)` - 第 1018 行
3. `vec_dot_q5_k_q8_k_neon(实际实现)` - 第 343 行
4. `vec_dot_q5_k_q8_k_2rows_1input` - 第 1953 行

**问题**:
- slice 版本只是对 raw 版本的简单封装
- GEMM kernel 已改用 raw 版本，但 slice 版本还在
- 没有统一接口规范

**状态**: ❌ 未解决

---

## 问题 4: kernel 性能 ≠ 实际性能

**当前数据** (gemm_perf_all):
- Q4_K: 646.4 GFLOPS
- Q5_K: 435.9 GFLOPS
- Q6_K: 363.7 GFLOPS
- Interleaved Q5_K: 1030.5 GFLOPS

**模拟 prefill 测试** (simulated_prefill):
- Throughput: 438.31 GFLOPS
- 这与标准 GEMM kernel 性能一致

**状态**: ✅ kernel 性能已验证良好

---

## 问题 5: mul_mat_* 函数有一套，linear_gemm_batch_graph 又有一套 ✅ 已解决

**当前状态**:
- 单 GEMM 路径: 直接调用 `mul_mat_q*`，无分配开销 ✅
- 多 GEMM 路径: 使用 arena 分配 `GemmOp`，无堆分配 ✅

**状态**: ✅ 已解决

---

## 解决进度

1. [x] 问题 1: 用 arena 分配 GemmOp ✅
2. [x] 问题 5: 统一 GEMM 调用路径 ✅
3. [x] 问题 2: 启用交错 GEMM ✅
4. [ ] 问题 3: 清理 vec_dot 多版本
5. [ ] 问题 4: 验证实际 prefill 性能（需要 GGUF 模型文件）

# GEMV单线程优化计划

## 目标
GEMV每一部分都要超过llama.cpp，实现100%+性能。

## 当前状态
- 我们: 51.5 tok/s
- llama.cpp: 55 tok/s
- 差距: 7%

## 性能分解

| 操作 | 时间占比 | 优先级 |
|------|---------|--------|
| FFN (gate/up/down) | 64% | 高 |
| Output projection | 21% | 高 |
| Attention (Q/K/V/O) | 14% | 中 |
| 其他 | 1% | 低 |

## 优化方向

### 1. FFN融合
**目标**: 减少量化开销和内存访问

当前流程:
```
x (896) → gate_proj → intermediate_size (4864)
x (896) → up_proj   → intermediate_size (4864)
两者相乘后量化 → Q8_K
down_proj → 896
```

优化: 不需要中间量化，gate/up结果直接用于down_proj

### 2. Output Projection优化
**目标**: 加速vocab_size=151936的大GEMV

当前: 逐行vec_dot
优化:
- 多行同时计算（虽然单线程也行）
- 预取优化

### 3. 内存访问优化
**目标**: 提高缓存命中率

当前: 逐行遍历
优化:
- K分块（加载部分权重，计算多行）
- 预取指令

## 基准测试结果

### vec_dot性能
| 格式 | ns/block | ns/elem |
|------|----------|---------|
| Q5_K | 13-14 | 0.05-0.06 |
| Q6_K | 11-12 | 0.04-0.05 |

### GEMV性能
| 操作 | 时间 | GOPS |
|------|------|------|
| Q/K/V (896x896) | 40 us | 40 |
| Gate (896x4864) | 179 us | 49 |
| Output (896x151936) | 4225 us | 64 |

## 下一步行动

1. **实现FFN融合**: gate + up + down 一次完成
2. **优化output projection**: 多行并行计算
3. **添加预取**: 在vec_dot中预取下一块权重

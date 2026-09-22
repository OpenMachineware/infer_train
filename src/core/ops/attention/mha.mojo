# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Jia Liu & InferTrain contributors
# core/ops/attention/mha.mojo
#
# Multi-head attention with GQA and a preallocated KV cache (M3).
#
# The kernel is assembled from the M1/M3 base kernels exactly as the spec
# asks: matmul (QKV projection + output projection), add_row (biases),
# rope (positional info on Q and K), softmax (inline, f32 for stability),
# and the cache-backed score/output accumulation.
#
# Layout notes (Qwen2 / GGUF):
#   * weights are GGUF layout, so q = x @ wq + bq needs no transposes;
#   * Q has n_heads heads of head_dim, K/V have n_kv_heads (GQA: query head
#     h reads KV head h * n_kv_heads // n_heads);
#   * the current token's position is start_pos; scores only attend to
#     positions <= start_pos (causal) - the cache is only filled that far;
#   * scale = 1/sqrt(head_dim) (HF Qwen2: no learned attn scale).
#
# This is the single-token decode path (T == 1); the prefill feeds one
# token at a time, which is trivially correct and fast enough for M3.
# Flash attention / batching land in M5.

from ...tensor import Tensor, tensor_zeros
from ...utils import unimplemented
from ..cpu.matmul_cpu import (
    matmul_weight_cpu,
    matmul_weight_cpu_backward,
    matmul_weight_cpu_threaded,
    matmul_weight_3_threaded,
)
from ..cpu.matmul_q8k_threaded import fused_qkv_projection, fused_qkv_projection_mixed
from ...cpu_features import detect_cpu_flags
from ..quantized.qweight import QWeight, qweight_from_fp16
from ..quantized.quant_types import QuantType
from ..cpu.add_cpu import add_row_cpu
from ..cpu.rope_cpu import (
    rope_cpu_dynamic,
    rope_cpu_backward,
    rope_cpu_rot,
)
from ..cpu.flash_attention_cpu import flash_attention_decode, flash_attention_prefill
from .kv_cache import KVCacheLayer
from std.utils.static_tuple import StaticTuple
from std.math import exp, sqrt
from ...thread_pool import now_ns


def _qkv_reshape[
    dtype: DType
](x: Tensor[dtype, 2], n_heads: Int, head_dim: Int) -> Tensor[dtype, 3]:
    """Reshape [T, hidden] to [n_heads, T, head_dim] with correct data permutation.

    Input layout: [T, n_heads * head_dim] - each row has all heads concatenated
    Output layout: [n_heads, T, head_dim] - each head has all tokens concatenated

    This requires data permutation, not just a view.
    """
    var n_tokens = x.shape()[0]
    var out = Tensor[dtype, 3](
        StaticTuple[Int, 3](n_heads, n_tokens, head_dim)
    )

    # SIMD-optimized transpose when head_dim is aligned to 16 (256-bit vector width for fp16)
    if head_dim % 16 == 0:
        var x_data = x.data()
        var out_data = out.data()

        for t in range(n_tokens):
            for h in range(n_heads):
                # Copy head_dim elements using SIMD (16 elements at a time)
                var src_offset = t * n_heads * head_dim + h * head_dim
                var dst_offset = (h * n_tokens + t) * head_dim

                var d = 0
                while d + 16 <= head_dim:
                    # Vector load and store
                    var vec = x_data.unsafe_load[width=16](offset=src_offset + d)
                    out_data.unsafe_offset(dst_offset + d).unsafe_store(vec)
                    d += 16

                # Handle remaining elements
                while d < head_dim:
                    out_data.unsafe_offset(dst_offset + d).unsafe_store(
                        x_data.unsafe_offset(src_offset + d).unsafe_load()
                    )
                    d += 1
    else:
        # Fallback: element-by-element copy
        for t in range(n_tokens):
            for h in range(n_heads):
                for d in range(head_dim):
                    out.set(
                        (h * n_tokens + t) * head_dim + d,
                        x.get(t * n_heads * head_dim + h * head_dim + d)
                    )

    return out


def _extract_token[
    dtype: DType
](x: Tensor[dtype, 3], token_idx: Int) -> Tensor[dtype, 2]:
    """Extract single token from [n_heads, n_tokens, head_dim] to [1, n_heads * head_dim].

    SIMD-optimized for head_dim aligned to 16.
    """
    var n_heads = x.shape()[0]
    var n_tokens = x.shape()[1]
    var head_dim = x.shape()[2]
    var hidden = n_heads * head_dim

    var out = Tensor[dtype, 2](StaticTuple[Int, 2](1, hidden))
    var x_data = x.data()
    var out_data = out.data()

    if head_dim % 16 == 0:
        for h in range(n_heads):
            var src_offset = (h * n_tokens + token_idx) * head_dim
            var dst_offset = h * head_dim

            var d = 0
            while d + 16 <= head_dim:
                var vec = x_data.unsafe_load[width=16](offset=src_offset + d)
                out_data.unsafe_offset(dst_offset + d).unsafe_store(vec)
                d += 16

            while d < head_dim:
                out_data.unsafe_offset(dst_offset + d).unsafe_store(
                    x_data.unsafe_offset(src_offset + d).unsafe_load()
                )
                d += 1
    else:
        for h in range(n_heads):
            for d in range(head_dim):
                out.set(h * head_dim + d, x.get((h * n_tokens + token_idx) * head_dim + d))

    return out


def _flat_view[
    dtype: DType
](x: Tensor[dtype, 3], hidden: Int) -> Tensor[dtype, 2]:
    """Reshape [n_heads, T, head_dim] to [T, hidden] with correct data permutation.

    Input layout: [n_heads, T, head_dim] - each head has all tokens concatenated
    Output layout: [T, n_heads * head_dim] - each row has all heads concatenated

    This requires data permutation, not just a view.
    """
    var n_heads = x.shape()[0]
    var n_tokens = x.shape()[1]
    var head_dim = x.shape()[2]
    if n_heads * head_dim != hidden:
        unimplemented("mha: bad reshape to flat")

    var out = Tensor[dtype, 2](
        StaticTuple[Int, 2](n_tokens, hidden)
    )

    # Permute data: [n_heads, T, head_dim] -> [T, n_heads, head_dim]
    # SIMD-optimized when head_dim is aligned to 16
    if head_dim % 16 == 0:
        var x_data = x.data()
        var out_data = out.data()

        for t in range(n_tokens):
            for h in range(n_heads):
                var src_offset = (h * n_tokens + t) * head_dim
                var dst_offset = t * hidden + h * head_dim

                var d = 0
                while d + 16 <= head_dim:
                    var vec = x_data.unsafe_load[width=16](offset=src_offset + d)
                    out_data.unsafe_offset(dst_offset + d).unsafe_store(vec)
                    d += 16

                while d < head_dim:
                    out_data.unsafe_offset(dst_offset + d).unsafe_store(
                        x_data.unsafe_offset(src_offset + d).unsafe_load()
                    )
                    d += 1
    else:
        for t in range(n_tokens):
            for h in range(n_heads):
                for d in range(head_dim):
                    out.set(
                        t * hidden + h * head_dim + d,
                        x.get((h * n_tokens + t) * head_dim + d)
                    )

    return out


struct MHAOptions(Copyable, ImplicitlyCopyable, Movable):
    """Variant switches for the generalized single-token MHA (M7).

    * `q_norm`/`k_norm`: per-head RMSNorm on Q/K with the passed weight
      vectors (hunyuan-dense + qwen35 full-attention layers);
    * `norm_before_rope`: qwen35 normalizes *before* RoPE, hunyuan-dense
      *after* RoPE;
    * `gate`: multiply the attention output by sigmoid(gate) before the
      output projection (qwen35 fused Q+gate projection);
    * `n_rot`: number of rotated dims (0 = all pairs, qwen35 MRoPE uses
      64 of 256).
    """

    var q_norm: Bool
    var k_norm: Bool
    var norm_before_rope: Bool
    var gate: Bool
    var n_rot: Int
    var norm_eps: Float32

    def __init__(out self):
        self.q_norm = False
        self.k_norm = False
        self.norm_before_rope = False
        self.gate = False
        self.n_rot = 0
        self.norm_eps = Float32(1e-6)


def mha_forward(
    x: Tensor[DType.float16, 2],
    wq: Tensor[DType.float16, 2],
    wk: Tensor[DType.float16, 2],
    wv: Tensor[DType.float16, 2],
    wo: Tensor[DType.float16, 2],
    bq: Tensor[DType.float16, 1],
    bk: Tensor[DType.float16, 1],
    bv: Tensor[DType.float16, 1],
    mut cache: KVCacheLayer,
    start_pos: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    rope_theta: Float32,
) -> Tensor[DType.float16, 2]:
    """M3/M7: the classic Qwen2 path (no Q/K norms, full RoPE, no gate).

    M11: fp16-only (the cached decode path is fp16 by design); the fp16
    weights are wrapped as `QWeight`s and projected through the same
    Q4-resident path as the quantized models.
    """
    var opts = MHAOptions()
    var ds = tensor_zeros[DType.float16, 1](StaticTuple[Int, 1](1))
    return mha_forward_v2(
        x,
        qweight_from_fp16(wq),
        qweight_from_fp16(wk),
        qweight_from_fp16(wv),
        qweight_from_fp16(wo),
        bq,
        bk,
        bv,
        Tensor[DType.float16, 1](StaticTuple[Int, 1](0)),
        Tensor[DType.float16, 1](StaticTuple[Int, 1](0)),
        cache,
        start_pos,
        n_heads,
        n_kv_heads,
        head_dim,
        rope_theta,
        opts,
        ds,
    )


def mha_forward_v2(
    x: Tensor[DType.float16, 2],
    wq: QWeight,
    wk: QWeight,
    wv: QWeight,
    wo: QWeight,
    bq: Tensor[DType.float16, 1],
    bk: Tensor[DType.float16, 1],
    bv: Tensor[DType.float16, 1],
    q_norm_w: Tensor[DType.float16, 1],
    k_norm_w: Tensor[DType.float16, 1],
    mut cache: KVCacheLayer,
    start_pos: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    rope_theta: Float32,
    opts: MHAOptions,
    dummy_scale: Tensor[DType.float16, 1],
) -> Tensor[DType.float16, 2]:
    """Generalized single-token MHA (M7), Q4-resident (M11).

    Qwen2 (defaults) -> identical to `mha_forward`.  hunyuan-dense and
    qwen35 full-attention layers pass the q/k norm weights and variant
    switches.  K/V are stored into the cache *after* RoPE/normalization.

    The Q/K/V/O projections are `QWeight`s: quantized weights are
    projected through the fused per-block-dequant matmul (`QWeight.proj`
    -> `matmul_quantized_cpu`, the dequantized values never leave the
    kernel scope), materialized fp16 weights through the threaded
    weight-major kernel.  Everything else (bias, RoPE, per-head Q/K norm,
    gate, KV cache, softmax) is unchanged from the M7 fp16 path.
    """
    # Check if we can use fused QKV projection (all K-quant types, not necessarily same)
    def is_kquant(t: Int) -> Bool:
        return t == 12 or t == 13 or t == 14 or t == 11 or t == 15  # Q4_K, Q5_K, Q6_K, Q2_K, Q3_K

    var use_fused = (
        wq.quantized and wk.quantized and wv.quantized and
        is_kquant(wq.ggml_type) and is_kquant(wk.ggml_type) and is_kquant(wv.ggml_type)
    )

    var q_flat: Tensor[DType.float16, 2]
    var k_flat: Tensor[DType.float16, 2]
    var v_flat: Tensor[DType.float16, 2]

    if use_fused:
        # Fused path: quantize x to Q8_K once, then compute all three projections
        # with potentially different K-quant types
        var flags = detect_cpu_flags()
        var (q_out, k_out, v_out) = fused_qkv_projection_mixed(
            x, wq.data, wk.data, wv.data, wq.ggml_type, wk.ggml_type, wv.ggml_type, flags
        )
        q_flat = q_out
        k_flat = k_out
        v_flat = v_out
    else:
        # Non-fused path: each projection quantizes x separately
        q_flat = wq.proj(x, dummy_scale)
        k_flat = wk.proj(x, dummy_scale)
        v_flat = wv.proj(x, dummy_scale)

    if bq.numel() > 0:
        q_flat = add_row_cpu[DType.float16](q_flat, bq)
    if bk.numel() > 0:
        k_flat = add_row_cpu[DType.float16](k_flat, bk)
    if bv.numel() > 0:
        v_flat = add_row_cpu[DType.float16](v_flat, bv)
    # qwen35 fuses Q+gate into wq ([q0,g0,q1,g1,...] per head): gather the
    # query part explicitly instead of the plain reshape.
    var q3 = tensor_zeros[DType.float16, 3](
        StaticTuple[Int, 3](n_heads, 1, head_dim)
    )
    if opts.gate:
        for h in range(n_heads):
            for d in range(head_dim):
                q3.set(h * head_dim + d, q_flat.get(h * 2 * head_dim + d))
    else:
        q3 = _qkv_reshape[DType.float16](q_flat, n_heads, head_dim)
    var k3 = _qkv_reshape[DType.float16](k_flat, n_kv_heads, head_dim)
    var v3 = _qkv_reshape[DType.float16](v_flat, n_kv_heads, head_dim)

    if opts.q_norm and opts.norm_before_rope:
        q3 = rms_norm_heads[DType.float16](q3, q_norm_w, opts.norm_eps)
    if opts.k_norm and opts.norm_before_rope:
        k3 = rms_norm_heads[DType.float16](k3, k_norm_w, opts.norm_eps)

    var q_rot: Tensor[DType.float16, 3]
    var k_rot: Tensor[DType.float16, 3]
    if opts.n_rot > 0 and opts.n_rot < head_dim:
        q_rot = rope_cpu_rot[DType.float16](
            q3, start_pos, rope_theta, opts.n_rot
        )
        k_rot = rope_cpu_rot[DType.float16](
            k3, start_pos, rope_theta, opts.n_rot
        )
    else:
        q_rot = rope_cpu_dynamic[DType.float16](q3, start_pos, rope_theta)
        k_rot = rope_cpu_dynamic[DType.float16](k3, start_pos, rope_theta)

    if opts.q_norm and not opts.norm_before_rope:
        q_rot = rms_norm_heads[DType.float16](q_rot, q_norm_w, opts.norm_eps)
    if opts.k_norm and not opts.norm_before_rope:
        k_rot = rms_norm_heads[DType.float16](k_rot, k_norm_w, opts.norm_eps)

    # store K/V into the cache (dense or paged; M7 1.4).  Quantized caches
    # (kv_cache_type Q4_0/Q8_0) quantize each (head, position) row on write
    # (set_kv_row -> quantize_row_q4_0/q8_0).
    # Paged mode: ensure capacity before write, allows dynamic growth.
    if cache.page_size > 0:
        cache.ensure_capacity(start_pos + 1)
    else:
        var max_len = cache.max_len
        if start_pos < 0 or start_pos >= max_len:
            unimplemented("mha: position beyond KV cache capacity")
    if cache.is_quantized():
        var k_row = tensor_zeros[DType.float16, 1](StaticTuple[Int, 1](head_dim))
        var v_row = tensor_zeros[DType.float16, 1](StaticTuple[Int, 1](head_dim))
        for h in range(n_kv_heads):
            for d in range(head_dim):
                k_row.set(d, k_rot.get(h * head_dim + d))
                v_row.set(d, v3.get(h * head_dim + d))
            cache.set_kv_row(h, start_pos, k_row, v_row)
    else:
        for h in range(n_kv_heads):
            for d in range(head_dim):
                cache.set_kv(
                    h,
                    start_pos,
                    d,
                    Float32(k_rot.get(h * head_dim + d)),
                    Float32(v3.get(h * head_dim + d)),
                )
    if start_pos + 1 > cache.filled:
        cache.filled = start_pos + 1
    var seq = start_pos + 1
    # sliding window (M7): skip positions older than the window
    var first = cache.first_position()
    if first < 0:
        first = 0
    var scale = Float32(1.0) / sqrt(Float32(head_dim))
    var out = tensor_zeros[DType.float16, 3](
        StaticTuple[Int, 3](n_heads, 1, head_dim)
    )

    # Flash Attention: process each head with online softmax
    # Note: Single-request threading doesn't help (memory contention on shared KV cache)
    # Use mha_forward_batch for multi-request parallel processing
    for h in range(n_heads):
        var kv_head = h * n_kv_heads // n_heads
        var q_vec = Tensor[DType.float16, 1](StaticTuple[Int, 1](head_dim))

        # Extract Q vector for this head
        for d in range(head_dim):
            q_vec.set(d, q_rot.get(h * head_dim + d))

        # Flash Attention decode
        var out_vec = flash_attention_decode(
            q_vec, cache, kv_head, start_pos, head_dim, scale
        )

        # Store result
        for d in range(head_dim):
            out.set(h * head_dim + d, out_vec.get(d))

    if opts.gate:
        # qwen35: fused Q+gate projection - the gate lives in the second
        # half of `q_flat`, interleaved per head: [q0, g0, q1, g1, ...]
        for h in range(n_heads):
            for d in range(head_dim):
                var g = Float32(q_flat.get(h * 2 * head_dim + head_dim + d))
                var s = Float32(1.0) / (Float32(1.0) + exp(-g))
                out.set(
                    h * head_dim + d,
                    Scalar[DType.float16](
                        Float32(out.get(h * head_dim + d)) * s
                    ),
                )
    var out_flat = _flat_view[DType.float16](out, n_heads * head_dim)
    return wo.proj(out_flat, dummy_scale)


def rms_norm_heads[
    dtype: DType
](
    x: Tensor[dtype, 3],
    weight: Tensor[dtype, 1],
    eps: Float32,
) -> Tensor[
    dtype, 3
]:
    """Per-head RMSNorm over the last dim (shared weight across heads).

    out[h, t, d] = x[h, t, d] / sqrt(mean(x[h, t, :]^2) + eps) * w[d]
    (hunyuan-dense / qwen35 attn_q_norm & attn_k_norm).
    """
    var n_heads = x.shape()[0]
    var n_tokens = x.shape()[1]
    var head_dim = x.shape()[2]
    if weight.shape()[0] != head_dim:
        unimplemented("rms_norm_heads: weight length != head_dim")
    var out = tensor_zeros[dtype, 3](x.shape())
    for h in range(n_heads):
        for t in range(n_tokens):
            var ss = Float32(0)
            var base = (h * n_tokens + t) * head_dim
            for d in range(head_dim):
                var v = Float32(x.get(base + d))
                ss += v * v
            var inv = Float32(1.0) / sqrt(ss / Float32(head_dim) + eps)
            for d in range(head_dim):
                out.set(
                    base + d,
                    Scalar[dtype](
                        Float32(x.get(base + d)) * inv * Float32(weight.get(d))
                    ),
                )
    return out


def _rms_norm_heads_f32_with_f16_w(
    x: Tensor[DType.float32, 3],
    weight: Tensor[DType.float16, 1],
    eps: Float32,
) -> Tensor[DType.float32, 3]:
    """FP32 per-head RMSNorm with FP16 weight (converts weight on-the-fly).

    Helper for FP32 prefill path.
    """
    var head_dim = x.shape()[2]
    if weight.shape()[0] != head_dim:
        unimplemented("_rms_norm_heads_f32_with_f16_w: weight length != head_dim")

    # Convert FP16 weight to FP32
    var w_f32 = tensor_zeros[DType.float32, 1](weight.shape())
    var w_total = weight.numel()
    var idx = 0
    while idx + 16 <= w_total:
        var vec = weight.data().unsafe_load[width=16](offset=idx)
        var vec_f32 = vec.cast[DType.float32]()
        w_f32.data().unsafe_offset(idx).unsafe_store(val=vec_f32)
        idx += 16
    while idx < w_total:
        w_f32.data().unsafe_offset(idx).unsafe_store(
            val=Float32(weight.data().unsafe_offset(idx).unsafe_load())
        )
        idx += 1

    return rms_norm_heads[DType.float32](x, w_f32, eps)


def multi_head_attention[
    dtype: DType, num_heads: Int, head_dim: Int
](
    query: Tensor[dtype, 3], key: Tensor[dtype, 3], value: Tensor[dtype, 3]
) -> Tensor[dtype, 3]:
    """Bare stateless MHA over [n_heads, T, head_dim] tensors (no cache).

    Full causal attention over the whole sequence; used by tests and kept
    for API parity with the M1 signature.
    """
    var n_tokens = query.shape()[1]
    if key.shape()[1] != n_tokens or value.shape()[1] != n_tokens:
        unimplemented("multi_head_attention: sequence mismatch")
    var scale = Float32(1.0) / sqrt(Float32(head_dim))
    var out = tensor_zeros[dtype, 3](query.shape())
    for h in range(num_heads):
        for t in range(n_tokens):
            var scores = List[Float32]()
            for t2 in range(t + 1):  # causal
                var acc = Float32(0)
                for d in range(head_dim):
                    acc += Float32(
                        query.get((h * n_tokens + t) * head_dim + d)
                    ) * Float32(key.get((h * n_tokens + t2) * head_dim + d))
                scores.append(acc * scale)
            var mx = Float32(-3.0e38)
            for i in range(len(scores)):
                if scores[i] > mx:
                    mx = scores[i]
            var total = Float32(0)
            for i in range(len(scores)):
                var e = exp(scores[i] - mx)
                scores[i] = e
                total += e
            for i in range(len(scores)):
                scores[i] = scores[i] / total
            for d in range(head_dim):
                var acc = Float32(0)
                for t2 in range(t + 1):
                    acc += scores[t2] * Float32(
                        value.get((h * n_tokens + t2) * head_dim + d)
                    )
                out.set((h * n_tokens + t) * head_dim + d, Scalar[dtype](acc))
    return out


def mha_forward_with_saved(
    x: Tensor[DType.float16, 2],
    wq: Tensor[DType.float16, 2],
    wk: Tensor[DType.float16, 2],
    wv: Tensor[DType.float16, 2],
    wo: Tensor[DType.float16, 2],
    bq: Tensor[DType.float16, 1],
    bk: Tensor[DType.float16, 1],
    bv: Tensor[DType.float16, 1],
    mut cache: KVCacheLayer,
    start_pos: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    rope_theta: Float32,
) -> Tuple[Tensor[DType.float16, 2], List[Tensor[DType.float16, 2]]]:
    var out = mha_forward(
        x,
        wq,
        wk,
        wv,
        wo,
        bq,
        bk,
        bv,
        cache,
        start_pos,
        n_heads,
        n_kv_heads,
        head_dim,
        rope_theta,
    )
    var saved = List[Tensor[DType.float16, 2]]()
    saved.append(x)
    return (out, saved^)


def mha_backward[
    dtype: DType
](grad_out: Tensor[dtype, 2], saved: List[Tensor[dtype, 2]]) -> List[
    Tensor[dtype, 2]
]:
    """Typed stub - the cached MHA backward lives behind the registry's
    erased dispatcher (see `mha_backward_erased` below); this typed entry
    only exists for API parity."""
    _ = grad_out
    _ = saved
    unimplemented("mha_backward: use the registry erased dispatcher")
    return List[Tensor[dtype, 2]]()


# -- M6: stateless full-sequence MHA (forward + backward) --------------------
#
# `mha_seq` is the training-friendly attention op: causal attention over a
# whole [M, hidden] sequence (no KV cache).  It composes the same kernels as
# the cached decode path (QKV projection + bias, RoPE, scaled scores,
# softmax, value mixing, output projection) so its backward is the exact
# Q/K/V + softmax + matmul chain the M6 spec asks for.


def _mha_seq_forward_typed[
    dtype: DType
](
    x: Tensor[dtype, 2],
    wq: Tensor[dtype, 2],
    wk: Tensor[dtype, 2],
    wv: Tensor[dtype, 2],
    wo: Tensor[dtype, 2],
    bq: Tensor[dtype, 1],
    bk: Tensor[dtype, 1],
    bv: Tensor[dtype, 1],
    start_pos: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    rope_theta: Float32,
) -> Tuple[
    Tensor[dtype, 2],
    Tensor[dtype, 3],
    Tensor[dtype, 3],
    Tensor[dtype, 3],
    Tensor[dtype, 3],
    Tensor[dtype, 2],
]:
    """Forward plus the intermediates the backward pass needs.

    Returns (out, q_rot, k_rot, v3, p, o_flat) where p is [n_heads, M, M]
    of attention probabilities (zero-padded above the causal diagonal).
    """
    var M = x.shape()[0]
    var hidden = x.shape()[1]
    var kv_hidden = wk.shape()[0]
    var q_flat = tensor_zeros[dtype, 2](StaticTuple[Int, 2](M, hidden))
    var k_flat = tensor_zeros[dtype, 2](StaticTuple[Int, 2](M, kv_hidden))
    var v_flat = tensor_zeros[dtype, 2](StaticTuple[Int, 2](M, kv_hidden))
    matmul_weight_3_threaded[dtype](x, wq, wk, wv, q_flat, k_flat, v_flat)
    if bq.numel() > 0:
        q_flat = add_row_cpu[dtype](q_flat, bq)
    if bk.numel() > 0:
        k_flat = add_row_cpu[dtype](k_flat, bk)
    if bv.numel() > 0:
        v_flat = add_row_cpu[dtype](v_flat, bv)
    # NOTE: the flat layout is [M, n_heads*head_dim] with the head index
    # fastest, so a plain [n_heads, M, head_dim] *view* would scramble the
    # heads for M > 1.  Gather explicitly.
    var q3 = tensor_zeros[dtype, 3](StaticTuple[Int, 3](n_heads, M, head_dim))
    var k3 = tensor_zeros[dtype, 3](
        StaticTuple[Int, 3](n_kv_heads, M, head_dim)
    )
    var v3 = tensor_zeros[dtype, 3](
        StaticTuple[Int, 3](n_kv_heads, M, head_dim)
    )
    for t in range(M):
        for h in range(n_heads):
            for d in range(head_dim):
                q3.set(
                    (h * M + t) * head_dim + d,
                    q_flat.get(t * hidden + h * head_dim + d),
                )
        for h in range(n_kv_heads):
            for d in range(head_dim):
                k3.set(
                    (h * M + t) * head_dim + d,
                    k_flat.get(t * kv_hidden + h * head_dim + d),
                )
                v3.set(
                    (h * M + t) * head_dim + d,
                    v_flat.get(t * kv_hidden + h * head_dim + d),
                )
    var q_rot = rope_cpu_dynamic[dtype](q3, start_pos, rope_theta)
    var k_rot = rope_cpu_dynamic[dtype](k3, start_pos, rope_theta)

    var scale = Float32(1.0) / sqrt(Float32(head_dim))
    var p = tensor_zeros[dtype, 3](StaticTuple[Int, 3](n_heads, M, M))
    var o = tensor_zeros[dtype, 3](StaticTuple[Int, 3](n_heads, M, head_dim))
    for h in range(n_heads):
        var kv = h * n_kv_heads // n_heads
        for t in range(M):
            var scores = List[Float32]()
            for t2 in range(t + 1):
                var acc = Float32(0)
                for d in range(head_dim):
                    acc += Float32(
                        q_rot.get((h * M + t) * head_dim + d)
                    ) * Float32(k_rot.get((kv * M + t2) * head_dim + d))
                scores.append(acc * scale)
            var mx = Float32(-3.0e38)
            for i in range(len(scores)):
                if scores[i] > mx:
                    mx = scores[i]
            var total = Float32(0)
            for i in range(len(scores)):
                var e = exp(scores[i] - mx)
                scores[i] = e
                total += e
            var inv = Float32(1.0) / total
            for i in range(len(scores)):
                scores[i] = scores[i] * inv
            for t2 in range(t + 1):
                p.set((h * M + t) * M + t2, Scalar[dtype](scores[t2]))
            for d in range(head_dim):
                var acc = Float32(0)
                for t2 in range(t + 1):
                    acc += scores[t2] * Float32(
                        v3.get((kv * M + t2) * head_dim + d)
                    )
                o.set((h * M + t) * head_dim + d, Scalar[dtype](acc))
    var o_flat = tensor_zeros[dtype, 2](StaticTuple[Int, 2](M, hidden))
    for t in range(M):
        for h in range(n_heads):
            for d in range(head_dim):
                o_flat.set(
                    t * hidden + h * head_dim + d,
                    o.get((h * M + t) * head_dim + d),
                )
    var out = matmul_weight_cpu_threaded[dtype](o_flat, wo)
    return (out, q_rot, k_rot, v3, p, o_flat)


def _mha_seq_backward_typed[
    dtype: DType
](
    grad_out: Tensor[dtype, 2],
    x: Tensor[dtype, 2],
    wq: Tensor[dtype, 2],
    wk: Tensor[dtype, 2],
    wv: Tensor[dtype, 2],
    wo: Tensor[dtype, 2],
    bq: Tensor[dtype, 1],
    bk: Tensor[dtype, 1],
    bv: Tensor[dtype, 1],
    q_rot: Tensor[dtype, 3],
    k_rot: Tensor[dtype, 3],
    v3: Tensor[dtype, 3],
    p: Tensor[dtype, 3],
    o_flat: Tensor[dtype, 2],
    start_pos: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    rope_theta: Float32,
) -> Tuple[
    Tensor[dtype, 2],
    Tensor[dtype, 2],
    Tensor[dtype, 2],
    Tensor[dtype, 2],
    Tensor[dtype, 2],
    Tensor[dtype, 1],
    Tensor[dtype, 1],
    Tensor[dtype, 1],
]:
    """Full backward of the stateless causal MHA."""
    var M = x.shape()[0]
    var hidden = x.shape()[1]
    var scale = Float32(1.0) / sqrt(Float32(head_dim))

    # 1. output projection: grad_o_flat = grad_out @ wo;
    #    grad_wo = grad_out^T @ o
    var mw_saved = List[Tensor[dtype, 2]]()
    mw_saved.append(o_flat)
    mw_saved.append(wo)
    var mw_grads = matmul_weight_cpu_backward[dtype](grad_out, mw_saved)
    var grad_o_flat = mw_grads[0]
    var grad_wo = mw_grads[1]

    var grad_o = tensor_zeros[dtype, 3](
        StaticTuple[Int, 3](n_heads, M, head_dim)
    )
    for t in range(M):
        for h in range(n_heads):
            for d in range(head_dim):
                grad_o.set(
                    (h * M + t) * head_dim + d,
                    grad_o_flat.get(t * hidden + h * head_dim + d),
                )
    var grad_qrot = tensor_zeros[dtype, 3](q_rot.shape())
    var grad_krot = tensor_zeros[dtype, 3](k_rot.shape())
    var grad_v = tensor_zeros[dtype, 3](v3.shape())

    for h in range(n_heads):
        var kv = h * n_kv_heads // n_heads
        for t in range(M):
            # g_p[t2] = <grad_o[h,t,:], v[kv,t2,:]>
            var dot = Float32(0)
            for t2 in range(t + 1):
                var acc = Float32(0)
                for d in range(head_dim):
                    acc += Float32(
                        grad_o.get((h * M + t) * head_dim + d)
                    ) * Float32(v3.get((kv * M + t2) * head_dim + d))
                dot += Float32(p.get((h * M + t) * M + t2)) * acc
            for t2 in range(t + 1):
                var acc = Float32(0)
                for d in range(head_dim):
                    acc += Float32(
                        grad_o.get((h * M + t) * head_dim + d)
                    ) * Float32(v3.get((kv * M + t2) * head_dim + d))
                var pt = Float32(p.get((h * M + t) * M + t2))
                var gs = pt * (acc - dot)
                # grad_v
                for d in range(head_dim):
                    grad_v.set(
                        (kv * M + t2) * head_dim + d,
                        Scalar[dtype](
                            Float32(grad_v.get((kv * M + t2) * head_dim + d))
                            + pt
                            * Float32(grad_o.get((h * M + t) * head_dim + d))
                        ),
                    )
                # grad_qrot / grad_krot
                for d in range(head_dim):
                    grad_qrot.set(
                        (h * M + t) * head_dim + d,
                        Scalar[dtype](
                            Float32(grad_qrot.get((h * M + t) * head_dim + d))
                            + gs
                            * scale
                            * Float32(k_rot.get((kv * M + t2) * head_dim + d))
                        ),
                    )
                    grad_krot.set(
                        (kv * M + t2) * head_dim + d,
                        Scalar[dtype](
                            Float32(grad_krot.get((kv * M + t2) * head_dim + d))
                            + gs
                            * scale
                            * Float32(q_rot.get((h * M + t) * head_dim + d))
                        ),
                    )

    # 2. RoPE backward (inverse rotation)
    var grad_q = rope_cpu_backward[dtype, 0, 0](
        grad_qrot, q_rot, start_pos, rope_theta
    )
    var grad_k = rope_cpu_backward[dtype, 0, 0](
        grad_krot, k_rot, start_pos, rope_theta
    )

    # 3. flatten + bias gradients (explicit scatter back to the flat layout)
    var kv_hidden = wk.shape()[0]
    var grad_q_flat = tensor_zeros[dtype, 2](StaticTuple[Int, 2](M, hidden))
    var grad_k_flat = tensor_zeros[dtype, 2](StaticTuple[Int, 2](M, kv_hidden))
    var grad_v_flat = tensor_zeros[dtype, 2](StaticTuple[Int, 2](M, kv_hidden))
    for t in range(M):
        for h in range(n_heads):
            for d in range(head_dim):
                grad_q_flat.set(
                    t * hidden + h * head_dim + d,
                    grad_q.get((h * M + t) * head_dim + d),
                )
        for h in range(n_kv_heads):
            for d in range(head_dim):
                grad_k_flat.set(
                    t * kv_hidden + h * head_dim + d,
                    grad_k.get((h * M + t) * head_dim + d),
                )
                grad_v_flat.set(
                    t * kv_hidden + h * head_dim + d,
                    grad_v.get((h * M + t) * head_dim + d),
                )
    var grad_bq = tensor_zeros[dtype, 1](bq.shape())
    var grad_bk = tensor_zeros[dtype, 1](bk.shape())
    var grad_bv = tensor_zeros[dtype, 1](bv.shape())
    for i in range(M):
        for j in range(hidden):
            grad_bq.set(
                j,
                Scalar[dtype](
                    Float32(grad_bq.get(j))
                    + Float32(grad_q_flat.get(i * hidden + j))
                ),
            )
        for j in range(kv_hidden):
            grad_bk.set(
                j,
                Scalar[dtype](
                    Float32(grad_bk.get(j))
                    + Float32(grad_k_flat.get(i * kv_hidden + j))
                ),
            )
            grad_bv.set(
                j,
                Scalar[dtype](
                    Float32(grad_bv.get(j))
                    + Float32(grad_v_flat.get(i * kv_hidden + j))
                ),
            )

    # 4. projection gradients: grad_x accumulates the three QKV terms
    var grad_x = tensor_zeros[dtype, 2](x.shape())
    var mwq_saved = List[Tensor[dtype, 2]]()
    mwq_saved.append(x)
    mwq_saved.append(wq)
    var mwq_grads = matmul_weight_cpu_backward[dtype](grad_q_flat, mwq_saved)
    grad_x = _add_t2[dtype](grad_x, mwq_grads[0])
    var grad_wq = mwq_grads[1]

    var mwk_saved = List[Tensor[dtype, 2]]()
    mwk_saved.append(x)
    mwk_saved.append(wk)
    var mwk_grads = matmul_weight_cpu_backward[dtype](grad_k_flat, mwk_saved)
    grad_x = _add_t2[dtype](grad_x, mwk_grads[0])
    var grad_wk = mwk_grads[1]

    var mwv_saved = List[Tensor[dtype, 2]]()
    mwv_saved.append(x)
    mwv_saved.append(wv)
    var mwv_grads = matmul_weight_cpu_backward[dtype](grad_v_flat, mwv_saved)
    grad_x = _add_t2[dtype](grad_x, mwv_grads[0])
    var grad_wv = mwv_grads[1]

    return (
        grad_x,
        grad_wq,
        grad_wk,
        grad_wv,
        grad_wo,
        grad_bq,
        grad_bk,
        grad_bv,
    )


def _add_t2[
    dtype: DType
](a: Tensor[dtype, 2], b: Tensor[dtype, 2]) -> Tensor[dtype, 2]:
    """Element-wise tensor add used by the MHA backward accumulation."""
    var out = tensor_zeros[dtype, 2](a.shape())
    for i in range(a.numel()):
        out.set(i, Scalar[dtype](Float32(a.get(i)) + Float32(b.get(i))))
    return out


def mha_forward_batch(
    x: Tensor[DType.float16, 2],
    wq: QWeight,
    wk: QWeight,
    wv: QWeight,
    wo: QWeight,
    bq: Tensor[DType.float16, 1],
    bk: Tensor[DType.float16, 1],
    bv: Tensor[DType.float16, 1],
    q_norm_w: Tensor[DType.float16, 1],
    k_norm_w: Tensor[DType.float16, 1],
    mut cache: KVCacheLayer,
    start_pos: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    rope_theta: Float32,
    opts: MHAOptions,
    dummy_scale: Tensor[DType.float16, 1],
) -> Tensor[DType.float16, 2]:
    """Batch prefill MHA (processes T tokens at once).

    Input x is [T, hidden], output is [T, hidden]. Each token at position t
    attends to all positions [0, start_pos + t] (causal). K/V for all T tokens
    are stored into the cache at positions [start_pos, start_pos + T).
    """
    var n_tokens = x.shape()[0]
    var _ = x.shape()[1]  # hidden, unused warning fix

    # Validate: for standard models, hidden == n_heads * head_dim
    # For Qwen3 and some models, hidden may differ (Q projection expands to n_heads * head_dim)
    var q_out_dim = n_heads * head_dim  # Expected Q output dimension

    # === Step 1: QKV Projections ===
    var t_qkv_start = now_ns()

    # Use fused projection for K-quant weights to avoid redundant Q8_K quantization
    # All Q, K, V weights are K-quant types (ggml_type 11-15) or IQ4_XS (23)
    var all_kquant = (wq.ggml_type >= 11 and wq.ggml_type <= 15) or wq.ggml_type == 23
    all_kquant = all_kquant and ((wk.ggml_type >= 11 and wk.ggml_type <= 15) or wk.ggml_type == 23)
    all_kquant = all_kquant and ((wv.ggml_type >= 11 and wv.ggml_type <= 15) or wv.ggml_type == 23)

    var q_flat: Tensor[DType.float16, 2]
    var k_flat: Tensor[DType.float16, 2]
    var v_flat: Tensor[DType.float16, 2]

    if all_kquant and wq.quantized and wk.quantized and wv.quantized:
        # Fused path: single Q8_K quantization, then threaded projections
        var flags = detect_cpu_flags()
        (q_flat, k_flat, v_flat) = fused_qkv_projection_mixed(
            x, wq.data, wk.data, wv.data,
            wq.ggml_type, wk.ggml_type, wv.ggml_type, flags
        )
    else:
        # Fallback: separate projections
        q_flat = wq.proj(x, dummy_scale, use_gpu=False)
        k_flat = wk.proj(x, dummy_scale, use_gpu=False)
        v_flat = wv.proj(x, dummy_scale, use_gpu=False)

    if bq.numel() > 0:
        q_flat = add_row_cpu[DType.float16](q_flat, bq)
    if bk.numel() > 0:
        k_flat = add_row_cpu[DType.float16](k_flat, bk)
    if bv.numel() > 0:
        v_flat = add_row_cpu[DType.float16](v_flat, bv)
    var t_qkv_end = now_ns()
    var qkv_us = (t_qkv_end - t_qkv_start) // 1000
    print("  QKV Proj:", qkv_us, "us (fused:", all_kquant, ")")

    # Handle fused Q+gate (qwen35)
    var q3 = tensor_zeros[DType.float16, 3](
        StaticTuple[Int, 3](n_heads, n_tokens, head_dim)
    )
    if opts.gate:
        # qwen35: fused Q+gate projection - extract Q part with SIMD
        var q_data = q_flat.data()
        var q3_data = q3.data()
        if head_dim % 16 == 0:
            for h in range(n_heads):
                for t in range(n_tokens):
                    var src_offset = t * 2 * head_dim + h * 2 * head_dim
                    var dst_offset = (h * n_tokens + t) * head_dim
                    var d = 0
                    while d + 16 <= head_dim:
                        var vec = q_data.unsafe_load[width=16](offset=src_offset + d)
                        q3_data.unsafe_offset(dst_offset + d).unsafe_store(vec)
                        d += 16
                    while d < head_dim:
                        q3_data.unsafe_offset(dst_offset + d).unsafe_store(
                            q_data.unsafe_offset(src_offset + d).unsafe_load()
                        )
                        d += 1
        else:
            for h in range(n_heads):
                for t in range(n_tokens):
                    for d in range(head_dim):
                        q3.set(
                            (h * n_tokens + t) * head_dim + d,
                            q_flat.get(t * 2 * head_dim + h * 2 * head_dim + d),
                        )
    else:
        q3 = _qkv_reshape[DType.float16](q_flat, n_heads, head_dim)
    var k3 = _qkv_reshape[DType.float16](k_flat, n_kv_heads, head_dim)
    var v3 = _qkv_reshape[DType.float16](v_flat, n_kv_heads, head_dim)

    # =========================================================================
    # Phase 1: Store K/V into cache (apply RoPE to K)
    # =========================================================================
    var t_rope_start = now_ns()
    for t in range(n_tokens):
        var pos = start_pos + t
        # Extract per-position K/V
        var k_t = _extract_token[DType.float16](k3, t)
        var v_t = _extract_token[DType.float16](v3, t)

        # Reshape K for RoPE
        var k3_t = _qkv_reshape[DType.float16](k_t, n_kv_heads, head_dim)

        # K norm before RoPE
        if opts.k_norm and opts.norm_before_rope:
            k3_t = rms_norm_heads[DType.float16](k3_t, k_norm_w, opts.norm_eps)

        # RoPE for K
        var k_rot: Tensor[DType.float16, 3]
        if opts.n_rot > 0 and opts.n_rot < head_dim:
            k_rot = rope_cpu_rot[DType.float16](k3_t, pos, rope_theta, opts.n_rot)
        else:
            k_rot = rope_cpu_dynamic[DType.float16](k3_t, pos, rope_theta)

        # K norm after RoPE
        if opts.k_norm and not opts.norm_before_rope:
            k_rot = rms_norm_heads[DType.float16](k_rot, k_norm_w, opts.norm_eps)

        # Store K/V into cache
        if cache.is_quantized():
            var k_row = tensor_zeros[DType.float16, 1](StaticTuple[Int, 1](head_dim))
            var v_row = tensor_zeros[DType.float16, 1](StaticTuple[Int, 1](head_dim))
            for h in range(n_kv_heads):
                for d in range(head_dim):
                    k_row.set(d, k_rot.get(h * head_dim + d))
                    v_row.set(d, v_t.get(h * head_dim + d))
                cache.set_kv_row(h, pos, k_row, v_row)
        else:
            for h in range(n_kv_heads):
                for d in range(head_dim):
                    cache.set_kv(
                        h,
                        pos,
                        d,
                        Float32(k_rot.get(h * head_dim + d)),
                        Float32(v_t.get(h * head_dim + d)),
                    )
        if pos + 1 > cache.filled:
            cache.filled = pos + 1

    var t_rope_end = now_ns()
    var rope_us = (t_rope_end - t_rope_start) // 1000
    # print("  RoPE+KV: ", rope_us, "us")

    # =========================================================================
    # Phase 2: Flash Attention for each head
    # =========================================================================
    var t_attn_start = now_ns()
    var out3 = tensor_zeros[DType.float16, 3](
        StaticTuple[Int, 3](n_heads, n_tokens, head_dim)
    )
    var scale = Float32(1.0) / sqrt(Float32(head_dim))

    for h in range(n_heads):
        var kv_head = h * n_kv_heads // n_heads

        # Extract Q for this head across all tokens [T, head_dim]
        var q_head = tensor_zeros[DType.float16, 2](
            StaticTuple[Int, 2](n_tokens, head_dim)
        )
        for t in range(n_tokens):
            for d in range(head_dim):
                q_head.set(t * head_dim + d, q3.get((h * n_tokens + t) * head_dim + d))

        # Q norm before RoPE (reshape to [1, T, head_dim] for rms_norm_heads)
        if opts.q_norm and opts.norm_before_rope:
            var q3_for_norm = _qkv_reshape[DType.float16](q_head, 1, head_dim)
            q3_for_norm = rms_norm_heads[DType.float16](q3_for_norm, q_norm_w, opts.norm_eps)
            # Extract back to [T, head_dim]
            for t in range(n_tokens):
                for d in range(head_dim):
                    q_head.set(t * head_dim + d, q3_for_norm.get(t * head_dim + d))

        # Reshape Q to [1, T, head_dim] for RoPE
        var q3_head = _qkv_reshape[DType.float16](q_head, 1, head_dim)

        # RoPE for Q
        var q_rot: Tensor[DType.float16, 3]
        if opts.n_rot > 0 and opts.n_rot < head_dim:
            q_rot = rope_cpu_rot[DType.float16](q3_head, start_pos, rope_theta, opts.n_rot)
        else:
            q_rot = rope_cpu_dynamic[DType.float16](q3_head, start_pos, rope_theta)

        # Q norm after RoPE
        if opts.q_norm and not opts.norm_before_rope:
            q_rot = rms_norm_heads[DType.float16](q_rot, q_norm_w, opts.norm_eps)

        # Extract Q back to [T, head_dim]
        var q_final = tensor_zeros[DType.float16, 2](
            StaticTuple[Int, 2](n_tokens, head_dim)
        )
        for t in range(n_tokens):
            for d in range(head_dim):
                q_final.set(t * head_dim + d, q_rot.get(t * head_dim + d))

        # Flash Attention
        var attn_out = flash_attention_prefill(
            q_final, cache, kv_head, start_pos, head_dim, scale
        )

        # Store result
        for t in range(n_tokens):
            for d in range(head_dim):
                out3.set((h * n_tokens + t) * head_dim + d, attn_out.get(t * head_dim + d))

    # Handle gate (qwen35)
    if opts.gate:
        for h in range(n_heads):
            for t in range(n_tokens):
                for d in range(head_dim):
                    var g = Float32(q_flat.get(t * 2 * head_dim + h * 2 * head_dim + head_dim + d))
                    var s = Float32(1.0) / (Float32(1.0) + exp(-g))
                    out3.set(
                        (h * n_tokens + t) * head_dim + d,
                        Scalar[DType.float16](
                            Float32(out3.get((h * n_tokens + t) * head_dim + d)) * s
                        ),
                    )

    var out_flat = _flat_view[DType.float16](out3, q_out_dim)

    var t_attn_end = now_ns()
    var attn_us = (t_attn_end - t_attn_start) // 1000
    print("  Attention:", attn_us, "us")

    # === Step 4: O Projection ===
    print("  out_flat shape:", out_flat.shape()[0], "x", out_flat.shape()[1])
    print("  wo ggml_type:", wo.ggml_type, "quantized:", wo.quantized)
    print("  wo n_out:", wo.n_out, "n_in:", wo.n_in)

    var t_o_start = now_ns()
    var result = wo.proj(out_flat, dummy_scale, use_gpu=False)
    var t_o_end = now_ns()
    var o_proj_us = (t_o_end - t_o_start) // 1000
    print("  O Proj:   ", o_proj_us, "us")

    return result


def mha_forward_batch_fp32(
    x: Tensor[DType.float32, 2],
    wq: QWeight,
    wk: QWeight,
    wv: QWeight,
    wo: QWeight,
    bq: Tensor[DType.float16, 1],
    bk: Tensor[DType.float16, 1],
    bv: Tensor[DType.float16, 1],
    q_norm_w: Tensor[DType.float16, 1],
    k_norm_w: Tensor[DType.float16, 1],
    mut cache: KVCacheLayer,
    start_pos: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    rope_theta: Float32,
    opts: MHAOptions,
) -> Tensor[DType.float32, 2]:
    """Batch prefill MHA in FP32 (processes T tokens at once).

    FP32 path for batch prefill: uses pre-dequantized FP32 weights with BLAS
    to avoid Mojo loop overhead in FP16->FP32 conversion.

    Input x is [T, hidden] FP32, output is [T, hidden] FP32. Each token at
    position t attends to all positions [0, start_pos + t] (causal). K/V for
    all T tokens are stored into the cache at positions [start_pos, start_pos + T).
    """
    var n_tokens = x.shape()[0]
    var q_out_dim = n_heads * head_dim

    # === Step 1: QKV Projections (FP32 BLAS with pre-dequantized weights) ===
    var t_qkv_start = now_ns()
    var q_flat = wq.proj_fp32(x)  # [T, n_heads * head_dim] FP32
    var k_flat = wk.proj_fp32(x)
    var v_flat = wv.proj_fp32(x)

    # Add biases (convert FP16 bias to FP32 on the fly)
    if bq.numel() > 0:
        for t in range(n_tokens):
            for d in range(q_flat.shape()[1]):
                q_flat.set(
                    t * q_flat.shape()[1] + d,
                    q_flat.get(t * q_flat.shape()[1] + d) + Float32(bq.get(d))
                )
    if bk.numel() > 0:
        for t in range(n_tokens):
            for d in range(k_flat.shape()[1]):
                k_flat.set(
                    t * k_flat.shape()[1] + d,
                    k_flat.get(t * k_flat.shape()[1] + d) + Float32(bk.get(d))
                )
    if bv.numel() > 0:
        for t in range(n_tokens):
            for d in range(v_flat.shape()[1]):
                v_flat.set(
                    t * v_flat.shape()[1] + d,
                    v_flat.get(t * v_flat.shape()[1] + d) + Float32(bv.get(d))
                )

    var t_qkv_end = now_ns()
    var qkv_us = (t_qkv_end - t_qkv_start) // 1000
    # print("  QKV Proj (FP32 BLAS):", qkv_us, "us")

    # Reshape QKV to [n_heads, T, head_dim] FP32
    var q3 = _qkv_reshape[DType.float32](q_flat, n_heads, head_dim)
    var k3 = _qkv_reshape[DType.float32](k_flat, n_kv_heads, head_dim)
    var v3 = _qkv_reshape[DType.float32](v_flat, n_kv_heads, head_dim)

    # === Step 2: Store K/V into cache (apply RoPE to K) ===
    var t_rope_start = now_ns()
    for t in range(n_tokens):
        var pos = start_pos + t
        var k_t = _extract_token[DType.float32](k3, t)
        var v_t = _extract_token[DType.float32](v3, t)
        var k3_t = _qkv_reshape[DType.float32](k_t, n_kv_heads, head_dim)

        if opts.k_norm and opts.norm_before_rope:
            k3_t = _rms_norm_heads_f32_with_f16_w(k3_t, k_norm_w, opts.norm_eps)

        var k_rot: Tensor[DType.float32, 3]
        if opts.n_rot > 0 and opts.n_rot < head_dim:
            k_rot = rope_cpu_rot[DType.float32](k3_t, pos, rope_theta, opts.n_rot)
        else:
            k_rot = rope_cpu_dynamic[DType.float32](k3_t, pos, rope_theta)

        if opts.k_norm and not opts.norm_before_rope:
            k_rot = _rms_norm_heads_f32_with_f16_w(k_rot, k_norm_w, opts.norm_eps)

        # Store K/V into cache (convert to FP16 for storage)
        if cache.is_quantized():
            var k_row = tensor_zeros[DType.float16, 1](StaticTuple[Int, 1](head_dim))
            var v_row = tensor_zeros[DType.float16, 1](StaticTuple[Int, 1](head_dim))
            for h in range(n_kv_heads):
                for d in range(head_dim):
                    k_row.set(d, Scalar[DType.float16](k_rot.get(h * head_dim + d)))
                    v_row.set(d, Scalar[DType.float16](v_t.get(h * head_dim + d)))
                cache.set_kv_row(h, pos, k_row, v_row)
        else:
            for h in range(n_kv_heads):
                for d in range(head_dim):
                    cache.set_kv(h, pos, d, k_rot.get(h * head_dim + d), v_t.get(h * head_dim + d))
        if pos + 1 > cache.filled:
            cache.filled = pos + 1

    var t_rope_end = now_ns()
    var rope_us = (t_rope_end - t_rope_start) // 1000
    # print("  RoPE+KV:", rope_us, "us")

    # === Step 3: Flash Attention (FP32) ===
    var t_attn_start = now_ns()
    var out3 = tensor_zeros[DType.float32, 3](
        StaticTuple[Int, 3](n_heads, n_tokens, head_dim)
    )
    var scale = Float32(1.0) / sqrt(Float32(head_dim))

    for h in range(n_heads):
        var kv_head = h * n_kv_heads // n_heads
        var q_head = tensor_zeros[DType.float32, 2](
            StaticTuple[Int, 2](n_tokens, head_dim)
        )
        for t in range(n_tokens):
            for d in range(head_dim):
                q_head.set(t * head_dim + d, q3.get((h * n_tokens + t) * head_dim + d))

        if opts.q_norm and opts.norm_before_rope:
            var q3_for_norm = _qkv_reshape[DType.float32](q_head, 1, head_dim)
            q3_for_norm = _rms_norm_heads_f32_with_f16_w(q3_for_norm, q_norm_w, opts.norm_eps)
            for t in range(n_tokens):
                for d in range(head_dim):
                    q_head.set(t * head_dim + d, q3_for_norm.get(t * head_dim + d))

        var q3_head = _qkv_reshape[DType.float32](q_head, 1, head_dim)
        var q_rot: Tensor[DType.float32, 3]
        if opts.n_rot > 0 and opts.n_rot < head_dim:
            q_rot = rope_cpu_rot[DType.float32](q3_head, start_pos, rope_theta, opts.n_rot)
        else:
            q_rot = rope_cpu_dynamic[DType.float32](q3_head, start_pos, rope_theta)

        if opts.q_norm and not opts.norm_before_rope:
            q_rot = _rms_norm_heads_f32_with_f16_w(q_rot, q_norm_w, opts.norm_eps)

        var q_final = tensor_zeros[DType.float32, 2](
            StaticTuple[Int, 2](n_tokens, head_dim)
        )
        for t in range(n_tokens):
            for d in range(head_dim):
                q_final.set(t * head_dim + d, q_rot.get(t * head_dim + d))

        # Convert Q to FP16 for flash attention (cache is FP16)
        var q_final_fp16 = tensor_zeros[DType.float16, 2](
            StaticTuple[Int, 2](n_tokens, head_dim)
        )
        var total_q = n_tokens * head_dim
        var idx = 0
        while idx + 16 <= total_q:
            var vec = q_final.data().unsafe_load[width=16](offset=idx)
            var vec_fp16 = vec.cast[DType.float16]()
            q_final_fp16.data().unsafe_offset(idx).unsafe_store(val=vec_fp16)
            idx += 16
        while idx < total_q:
            q_final_fp16.data().unsafe_offset(idx).unsafe_store(
                val=Scalar[DType.float16](q_final.data().unsafe_offset(idx).unsafe_load())
            )
            idx += 1

        # Flash attention (FP16 Q + FP16 cache -> FP16 output)
        var attn_out_fp16 = flash_attention_prefill(
            q_final_fp16, cache, kv_head, start_pos, head_dim, scale
        )

        # Convert attention output back to FP32
        var attn_out = tensor_zeros[DType.float32, 2](
            StaticTuple[Int, 2](n_tokens, head_dim)
        )
        idx = 0
        while idx + 16 <= total_q:
            var vec = attn_out_fp16.data().unsafe_load[width=16](offset=idx)
            var vec_fp32 = vec.cast[DType.float32]()
            attn_out.data().unsafe_offset(idx).unsafe_store(val=vec_fp32)
            idx += 16
        while idx < total_q:
            attn_out.data().unsafe_offset(idx).unsafe_store(
                val=Float32(attn_out_fp16.data().unsafe_offset(idx).unsafe_load())
            )
            idx += 1

        for t in range(n_tokens):
            for d in range(head_dim):
                out3.set((h * n_tokens + t) * head_dim + d, attn_out.get(t * head_dim + d))

    var out_flat = _flat_view[DType.float32](out3, q_out_dim)
    var t_attn_end = now_ns()
    var attn_us = (t_attn_end - t_attn_start) // 1000
    # print("  Attention:", attn_us, "us")

    # === Step 4: O Projection (FP32 BLAS) ===
    var t_o_start = now_ns()
    var result = wo.proj_fp32(out_flat)
    var t_o_end = now_ns()
    var o_proj_us = (t_o_end - t_o_start) // 1000
    # print("  O Proj (FP32 BLAS):", o_proj_us, "us")

    return result

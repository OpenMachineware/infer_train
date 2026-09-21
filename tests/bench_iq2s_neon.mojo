# Benchmark IQ2_S × Q8_K performance

from src.core.ops.cpu.simd.iq2s_q8k_neon import vec_dot_iq2s_q8k_neon
from src.core.thread_pool import now_ns
from std.memory.alloc import unsafe_alloc
from std.memory import Pointer
from std.origin import MutUntrackedOrigin

def main():
    var nb = 1000
    var iterations = 10000
    var warmup = 1000

    # Allocate test data
    # IQ2_S block: 82 bytes
    # Q8_K block: 292 bytes
    var x = unsafe_alloc[UInt8](nb * 82, alignment=64)
    var y = unsafe_alloc[UInt8](nb * 292, alignment=64)

    # Initialize IQ2_S data (matching llama.cpp)
    # Layout:
    # - d: FP16 (2 bytes, offset 0)
    # - qs[64]: grid indices (64 bytes, offset 2)
    # - qh[8]: high bits (8 bytes, offset 66)
    # - scales[8]: scales (8 bytes, offset 74)
    for i in range(nb):
        var x_base = i * 82

        # d = 1.0 (FP16) - manual store
        # FP16 1.0 = 0x3C00 (little-endian: 0x00, 0x3C)
        x.unsafe_store(offset=x_base, val=UInt8(0x00))
        x.unsafe_store(offset=x_base + 1, val=UInt8(0x3C))

        # qs[64]: grid indices
        for j in range(64):
            x.unsafe_store(offset=x_base + 2 + j, val=UInt8((i + j) % 256))

        # qh[8]: high bits
        for j in range(8):
            x.unsafe_store(offset=x_base + 66 + j, val=UInt8(0))

        # scales[8]: scales
        for j in range(8):
            x.unsafe_store(offset=x_base + 74 + j, val=UInt8(0))

    # Initialize Q8_K data (matching llama.cpp)
    for i in range(nb):
        var y_base = i * 292

        # d = 1.0 (FP32)
        y.unsafe_offset(y_base).unsafe_bitcast[Scalar[DType.float32]]().unsafe_store(Scalar[DType.float32](1.0))

        # qs[256]: signed int8 values
        for j in range(256):
            var val = (j + 1) % 256
            if val >= 128:
                val = val - 256
            y.unsafe_store(offset=y_base + 4 + j, val=UInt8(val & 0xFF))

    var x_ptr = Pointer[UInt8, MutUntrackedOrigin](x)
    var y_ptr = Pointer[UInt8, MutUntrackedOrigin](y)

    # Warmup - use the kernel correctly
    for _ in range(warmup):
        var _ = vec_dot_iq2s_q8k_neon(x_ptr, y_ptr, nb)

    # Benchmark
    var start = now_ns()
    var result = Float32(0)
    for _ in range(iterations):
        result = Float32(0)  # Reset each iteration
        result += vec_dot_iq2s_q8k_neon(x_ptr, y_ptr, nb)
    var elapsed = now_ns() - start

    var elapsed_ns = Float64(elapsed)
    var elapsed_ms = elapsed_ns / 1e6
    var flops = 2.0 * Float64(nb) * 256.0 * Float64(iterations) * 1e9 / elapsed_ns
    var gflops = flops / 1e9

    print("IQ2_S Mojo benchmark (nb=", nb, ")")
    print("  Result: ", result)
    print("  Time: ", elapsed_ms, " ms")
    print("  GFLOPS: ", gflops)

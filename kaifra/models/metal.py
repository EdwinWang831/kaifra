"""Optional inference kernels for packed native decoders on Apple MPS."""

import torch


def _compile(source, dtype):
    if not hasattr(torch.mps, "compile_shader"):
        raise ValueError("Metal kernels require PyTorch with torch.mps.compile_shader")
    scalar = {
        torch.bfloat16: "bfloat",
        torch.float16: "half",
        torch.float32: "float",
    }.get(dtype)
    if scalar is None:
        raise ValueError("Metal kernels support float32, float16 and bfloat16")
    return torch.mps.compile_shader(source.replace("__SCALAR__", scalar))


_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;
using scalar_t = __SCALAR__;

// Q and K can be views of the same packed projection, with different row
// strides after normalization. Each thread writes both halves of one pair.
kernel void rotary(
    device const scalar_t *q, device const scalar_t *k,
    device const scalar_t *cosine, device const scalar_t *sine,
    device scalar_t *rq, device scalar_t *rk,
    constant uint &nq, constant uint &sq, constant uint &sk,
    uint3 i [[thread_position_in_grid]], uint3 grid [[threads_per_grid]]) {
    // Preserve the rounding of the two multiplications before the addition.
    #pragma clang fp contract(off)
    const bool query = i.y < nq;
    const uint head = query ? i.y : i.y - nq;
    const uint heads = query ? nq : grid.y - nq;
    const uint half_dim = grid.x;
    const uint dim = 2 * half_dim;
    const uint off = head * dim + i.x;
    const ulong src = ulong(i.z) * (query ? sq : sk) + off;
    const ulong dst = ulong(i.z) * (heads * dim) + off;
    const ulong pos = ulong(i.z) * dim + i.x;
    device const scalar_t *x = query ? q : k;
    device scalar_t *y = query ? rq : rk;
    const scalar_t a = x[src], b = x[src + half_dim];
    // Odd vector tails in CPU-generated FP32 tables can round each half differently.
    y[dst] = scalar_t(a * cosine[pos]) - scalar_t(b * sine[pos]);
    y[dst + half_dim] = scalar_t(b * cosine[pos + half_dim])
                      + scalar_t(a * sine[pos + half_dim]);
}

kernel void gemma_scale(
    device const scalar_t *input, device const float *scale,
    device scalar_t *output, device const float *mean_square,
    constant uint &heads, constant uint &stride, constant float &eps,
    uint2 i [[thread_position_in_grid]], uint2 grid [[threads_per_grid]]) {
    #pragma clang fp contract(off)
    const ulong src = ulong(i.y / heads) * stride + (i.y % heads) * grid.x + i.x;
    const float inv = 1.0f / precise::sqrt(mean_square[i.y] + eps);
    output[ulong(i.y) * grid.x + i.x] = scalar_t(float(input[src]) * inv * scale[i.x]);
}
"""


class MetalKernels:
    """One compiled library per model. Parameters and KV stay in PyTorch."""

    def __init__(self, dtype):
        library = _compile(_SOURCE, dtype)
        self._rotary = library.rotary
        self._scale = library.gemma_scale

    def rotary(self, q, k, cos, sin):
        rows, q_heads, dim = q.shape
        rq = torch.empty_like(q, memory_format=torch.contiguous_format)
        rk = torch.empty_like(k, memory_format=torch.contiguous_format)
        self._rotary(
            q,
            k,
            cos,
            sin,
            rq,
            rk,
            q_heads,
            q.stride(0),
            k.stride(0),
            threads=(dim // 2, q_heads + k.size(1), rows),
        )
        return rq, rk

    def normalize(self, x, scale, eps, mean_square):
        heads = x.size(1) if x.ndim == 3 else 1
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        self._scale(
            x,
            scale,
            out,
            mean_square,
            heads,
            x.stride(0),
            float(eps),
            threads=(x.size(-1), mean_square.numel()),
        )
        return out


class MetalMatvec:
    """Share weights across two to four independent BF16 decode rows."""

    def __init__(self):
        from importlib.resources import files

        source = files(__package__).joinpath("matvec.metal").read_text(encoding="utf-8")
        library = _compile(source, torch.bfloat16)
        self.kernels = {2: library.matvec2, 3: library.matvec3, 4: library.matvec4}

    def __call__(self, x, weight, bias=None):
        assert bias is None
        rows, width = x.shape
        columns = weight.size(0)
        out = x.new_empty((rows, columns))
        self.kernels[rows](
            x, weight, out, width // 8, threads=(32 * columns,), group_size=(128,)
        )
        return out


class MetalPagedDecode:
    """Direct attention and KV append over a single MPS storage buffer."""

    def __init__(self, dtype, head_dim, page_size, scale, *, round_probs=False):
        from importlib.resources import files

        if head_dim not in (32, 64, 128, 256):
            raise ValueError("Metal attention requires head_dim 32, 64, 128 or 256")
        src = files(__package__).joinpath("paged.metal").read_text(encoding="utf-8")
        library = _compile(
            src.replace("__HEAD_DIM__", str(head_dim)).replace(
                "__PAGE_SIZE__", str(page_size)
            ),
            dtype,
        )
        self.kernel = library.paged_scores if round_probs else library.paged_decode
        self.project = library.paged_values if round_probs else None
        self.scale = float(scale if scale is not None else head_dim**-0.5)

    def __call__(self, q, k, v, cache, table, layer, layers, length):
        # Q and K come from RoPE. V remains a strided view of the QKV projection.
        batch, heads, dim = q.shape
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
        layout = table.size(1), layer, layers, k.size(1)
        blocks = dict(threads=(512, heads, batch), group_size=(512, 1, 1))
        if self.project is not None:
            result = q.new_empty((batch, heads, length))
            grid = dict(threads=(length, heads, batch))
        else:
            result, grid = out, blocks
        self.kernel(
            q.contiguous(),
            k.contiguous(),
            v,
            result,
            cache,
            table,
            *layout,
            v.stride(0),
            self.scale,
            **grid,
        )
        if self.project is not None:
            probs = result.softmax(-1, dtype=torch.float32).to(q.dtype)
            self.project(
                probs,
                cache,
                table,
                out,
                *layout,
                length,
                threads=(512 * (dim // 32), heads, batch),
                group_size=(512, 1, 1),
            )
        return out

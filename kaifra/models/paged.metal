// Direct single-token attention over layer units in the paged KV arena.
#include <metal_stdlib>
using namespace metal;
using T = __SCALAR__;
constant constexpr uint D = __HEAD_DIM__;
constant constexpr uint B = __PAGE_SIZE__;
constant constexpr uint W = D / 32;
constant constexpr uint G = 16;

// A table row holds [first offset, valid length, layer units of each page...].
// One unit holds contiguous K then V, each [kv_heads, page_size, head_dim].
inline ulong key_offset(device const int *line, uint pos, uint layer,
                        uint layers, uint kv_head, uint span) {
    const uint i = line[0] + pos;
    const uint unit = line[2 + (i / B) * layers + layer];
    return ulong(unit) * 2 * span + (kv_head * B + i % B) * D;
}

// One threadgroup per (row, query head). SIMD groups accumulate independent
// online softmax numerators and weights over disjoint subsets of the sequence.
kernel void paged_decode(
    device const T *q, device const T *k, device const T *v, device T *out,
    device T *cache, device const int *table,
    constant uint &row_width, constant uint &layer, constant uint &layers,
    constant uint &kv_heads, constant uint &v_stride, constant float &scale,
    uint3 group [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint g [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[G * (D + 2)];
    const uint row = group.z, head = group.y, heads = grid.y;
    const uint repeats = heads / kv_heads, kv_head = head / repeats;
    const uint qi = (row * heads + head) * D;
    const uint ki = (row * kv_heads + kv_head) * D;
    const uint vi = row * v_stride + kv_head * D;
    const uint span = kv_heads * B * D;
    device const int *line = table + row * row_width;
    const uint length = line[1];
    float query[W], sum[W] = {0};
    for (uint j = 0; j < W; ++j) query[j] = float(q[qi + j * 32 + lane]);
    float weight = 0, maximum = -INFINITY;
    for (uint pos = g; pos < length; pos += G) {
        const ulong base = key_offset(line, pos, layer, layers, kv_head, span);
        const bool last = pos + 1 == length;
        float dot = 0.f, vals[W];
        for (uint j = 0; j < W; ++j) {
            const uint x = j * 32 + lane;
            // All heads read the new KV from the projection. One appends it.
            const T key = last ? k[ki + x] : cache[base + x];
            const T value = last ? v[vi + x] : cache[base + span + x];
            if (last && head % repeats == 0) {
                cache[base + x] = key;
                cache[base + span + x] = value;
            }
            dot += float(key) * query[j];
            vals[j] = float(value);
        }
        const float score = simd_sum(dot) * scale;
        const float m = max(maximum, score);
        const float a = fast::exp(maximum - m), b = fast::exp(score - m);
        weight = weight * a + b;
        for (uint j = 0; j < W; ++j) sum[j] = sum[j] * a + b * vals[j];
        maximum = m;
    }
    const uint index = g * (D + 2);
    if (lane == 0) {
        partial[index + D] = maximum;
        partial[index + D + 1] = weight;
    }
    for (uint j = 0; j < W; ++j) partial[index + j * 32 + lane] = sum[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (g == 0) {
        const float m = simd_max(lane < G ? partial[lane * (D + 2) + D] : -INFINITY);
        float z = 0;
        for (uint j = 0; j < W; ++j) sum[j] = 0;
        for (uint w = 0; w < G; ++w) {
            const uint base = w * (D + 2);
            const float factor = fast::exp(partial[base + D] - m);
            z += factor * partial[base + D + 1];
            for (uint j = 0; j < W; ++j) sum[j] += factor * partial[base + j * 32 + lane];
        }
        for (uint j = 0; j < W; ++j) out[qi + j * 32 + lane] = T(sum[j] / z);
    }
}

// Llama BF16 has near-tied logits sensitive to rounding before and after
// softmax. Keep scores and probabilities, but still never gather the KV.
kernel void paged_scores(
    device const T *q, device const T *k, device const T *v, device T *scores,
    device T *cache, device const int *table,
    constant uint &row_width, constant uint &layer, constant uint &layers,
    constant uint &kv_heads, constant uint &v_stride, constant float &scale,
    uint3 gid [[thread_position_in_grid]], uint3 grid [[threads_per_grid]]) {
    const uint row = gid.z, head = gid.y, heads = grid.y;
    const uint repeats = heads / kv_heads, kv_head = head / repeats;
    const uint qi = (row * heads + head) * D;
    const uint ki = (row * kv_heads + kv_head) * D;
    const uint vi = row * v_stride + kv_head * D;
    const uint span = kv_heads * B * D;
    device const int *line = table + row * row_width;
    const uint length = line[1];
    const uint dst = (row * heads + head) * grid.x + gid.x;
    if (gid.x >= length) {
        scores[dst] = T(-INFINITY);
        return;
    }
    const ulong base = key_offset(line, gid.x, layer, layers, kv_head, span);
    const bool last = gid.x + 1 == length;
    device const T *keys = last ? k + ki : cache + base;
    // Pair adjacent products within each 16-wide tile, then combine halves.
    float dot = 0;
    for (uint d = 0; d < D; d += 16) {
        float pair[8];
        for (uint j = 0; j < 8; ++j) {
            const uint x = d + 2 * j;
            pair[j] = float(q[qi + x]) * float(keys[x])
                    + float(q[qi + x + 1]) * float(keys[x + 1]);
        }
        for (uint j = 0; j < 4; ++j) dot += pair[j] + pair[j + 4];
    }
    if (last && head % repeats == 0) {
        for (uint d = 0; d < D; ++d) {
            cache[base + d] = k[ki + d];
            cache[base + span + d] = v[vi + d];
        }
    }
    scores[dst] = T(float(T(dot)) * scale);
}

kernel void paged_values(
    device const T *prob, device const T *cache, device const int *table, device T *out,
    constant uint &row_width, constant uint &layer, constant uint &layers,
    constant uint &kv_heads, constant uint &width,
    uint3 group [[threadgroup_position_in_grid]], uint3 grid [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]], uint g [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[32 * 32];
    const uint row = group.z, head = group.y, heads = grid.y;
    const uint kv_head = head / (heads / kv_heads);
    device const int *line = table + row * row_width;
    const uint length = line[1];
    const uint d = group.x * 32 + lane;
    const uint span = kv_heads * B * D;
    // Mirror MPS's short and tiled value reductions. Each threadgroup
    // produces 32 output features, with FP32 accumulation even for BF16 KV.
    float sums[4] = {0};
    const uint stride = length <= 64 ? 32 : 64;
    const uint pack = stride / G;
    for (uint j = g * pack; j < length; j += stride) {
        for (uint x = 0; x < pack && j + x < length; ++x) {
            const ulong base = key_offset(line, j + x, layer, layers, kv_head, span);
            sums[x] += float(prob[(row * heads + head) * width + j + x])
                     * float(cache[base + span + d]);
        }
    }
    if (length <= 32) {
        partial[2 * g * 32 + lane] = sums[0];
        partial[(2 * g + 1) * 32 + lane] = sums[1];
    } else {
        partial[g * 32 + lane] = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (g == 0) {
        float vals[G];
        for (uint i = 0; i < G; ++i) vals[i] = partial[i * 32 + lane];
        if (length <= 32) {
            for (uint i = 0; i < G; ++i) vals[i] += partial[(i + G) * 32 + lane];
            for (uint s = G / 2; s > 0; s /= 2)
                for (uint w = 0; w < s; ++w) vals[w] += vals[w + s];
        } else {
            for (uint s = 1; s < G; s *= 2)
                for (uint w = 0; w < G; w += 2 * s) vals[w] += vals[w + s];
        }
        out[(row * heads + head) * D + d] = T(vals[0]);
    }
}

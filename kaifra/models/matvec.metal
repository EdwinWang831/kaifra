// Batch a few independent BF16 matrix-vector products. A SIMD group owns
// one output feature and reads each weight once for the whole request tile.
#include <metal_stdlib>
using namespace metal;
struct alignas(16) Stripe { bfloat values[8]; };

template <uint Rows>
inline void project(device const Stripe *input, device const Stripe *weights,
                    device bfloat *output, uint depth, uint tid, uint threads) {
    const uint feature = tid / 32;
    device const Stripe *column = weights + ulong(feature) * depth;
    float sums[Rows] = {0};
    for (uint i = tid % 32; i < depth;) {
        // The single-row MPS reduction interleaves four 256-element blocks,
        // then handles remaining blocks one by one. Changing the order can
        // flip a BF16 tie several layers after this projection.
        if (depth - i > 96) {
            Stripe w[4], x[Rows][4];
            for (uint j = 0; j < 4; ++j) {
                w[j] = column[i + 32 * j];
                for (uint r = 0; r < Rows; ++r)
                    x[r][j] = input[r * depth + i + 32 * j];
            }
            for (uint k = 0; k < 8; ++k)
                for (uint j = 0; j < 4; ++j)
                    for (uint r = 0; r < Rows; ++r)
                        sums[r] += float(x[r][j].values[k]) * float(w[j].values[k]);
            i += 128;
        } else {
            Stripe w = column[i];
            for (uint r = 0; r < Rows; ++r) {
                Stripe x = input[r * depth + i];
                for (uint k = 0; k < 8; ++k)
                    sums[r] += float(x.values[k]) * float(w.values[k]);
            }
            i += 32;
        }
    }
    for (uint r = 0; r < Rows; ++r) {
        float total = simd_sum(sums[r]);
        if (tid % 32 == 0) output[r * (threads / 32) + feature] = bfloat(total);
    }
}

#define MATVEC(N)                                                               \
kernel void matvec##N(device const Stripe *input, device const Stripe *weights,  \
                      device bfloat *output, constant uint &depth,               \
                      uint tid [[thread_position_in_grid]],                     \
                      uint threads [[threads_per_grid]]) {                      \
    project<N>(input, weights, output, depth, tid, threads);                     \
}
MATVEC(2)
MATVEC(3)
MATVEC(4)

#include <metal_stdlib>
using namespace metal;

inline float load_fp16_le(device const uchar *p) {
    const ushort bits = ushort(p[0]) | (ushort(p[1]) << 8);
    return float(as_type<half>(bits));
}

inline float2 scale_min(device const uchar *s, uint g) {
    if (g < 4) {
        return float2(s[g] & 63, s[g + 4] & 63);
    }
    return float2((s[g + 4] & 15) | ((s[g - 4] & 192) >> 2),
                  (s[g + 4] >> 4) | ((s[g] & 192) >> 2));
}

// One SIMD group per row. Adjacent lanes read adjacent packed bytes. The
// low/high nibble pair spans two consecutive groups of 32 input elements.
kernel void q4_k_gemv(device const uchar *weights [[buffer(0)]],
                      device const float *input [[buffer(1)]],
                      device float *output [[buffer(2)]],
                      constant uint &blocks_per_row [[buffer(3)]],
                      uint row [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint width [[threads_per_simdgroup]]) {
    float sum = 0.0f;
    for (uint b = 0; b < blocks_per_row; ++b) {
        const size_t index = size_t(row) * blocks_per_row + b;
        device const uchar *block = weights + index * 144;
        device const float *x = input + size_t(b) * 256;
        const float2 factors(load_fp16_le(block), load_fp16_le(block + 2));
        for (uint pair = 0; pair < 4; ++pair) {
            const float2 lo = factors * scale_min(block + 4, 2 * pair);
            const float2 hi = factors * scale_min(block + 4, 2 * pair + 1);
            for (uint i = lane; i < 32; i += width) {
                const uchar q = block[16 + 32 * pair + i];
                const uint j = 64 * pair + i;
                sum = fma(fma(lo.x, float(q & 15), -lo.y), x[j], sum);
                sum = fma(fma(hi.x, float(q >> 4), -hi.y), x[j + 32], sum);
            }
        }
    }
    const float dot = simd_sum(sum);
    if (lane == 0) {
        output[row] = dot;
    }
}

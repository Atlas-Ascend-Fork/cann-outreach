#include "kernel_operator.h"
using namespace AscendC;

namespace {
// Decode the magnitude of an integer-valued binary16 exactly. All valid
// magnitudes fit in 16 unsigned bits, including the largest finite half.
constexpr uint32_t invalid = 65536;
__aicore__ inline uint32_t magnitude(uint16_t bits)
{
    uint32_t raw = bits & 0x7fff;
    if (raw == 0) return 0;
    uint32_t exponent = raw >> 10;
    if (exponent < 15 || exponent == 31) return invalid;
    uint32_t significand = 1024 + (raw & 1023);
    if (exponent >= 25) return significand << (exponent - 25);
    uint32_t shift = 25 - exponent;
    if (significand & ((1u << shift) - 1)) return invalid;
    return significand >> shift;
}

__aicore__ inline uint16_t gcdHalf(uint16_t a, uint16_t b)
{
    uint32_t u = magnitude(a);
    uint32_t v = magnitude(b);
    if (u == invalid || v == invalid) return 0x7e00;
    while (v != 0) {
        uint32_t r = u % v;
        u = v;
        v = r;
    }
    if (u == 0) return 0;
    // The gcd is exactly representable. Its odd part divides the odd part
    // of either nonzero input, so it has at most 11 significant bits.
    uint32_t exponent = 25;
    while (u >= 2048) { u >>= 1; ++exponent; }
    while (u < 1024) { u <<= 1; --exponent; }
    return static_cast<uint16_t>((exponent << 10) | (u - 1024));
}
}

extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3)
{
    GlobalTensor<uint16_t> a, b, dst;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(self));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(other));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(out));
    const uint32_t as[4] = {a0, a1, a2, a3};
    const uint32_t bs[4] = {b0, b1, b2, b3};
    uint32_t dims[4], strideA[4], strideB[4];
    uint32_t sizeA = 1, sizeB = 1, count = 1;
    for (int d = 3; d >= 0; --d) {
        dims[d] = as[d] == 1 ? bs[d] : as[d];
        strideA[d] = as[d] == 1 ? 0 : sizeA;
        strideB[d] = bs[d] == 1 ? 0 : sizeB;
        sizeA *= as[d];
        sizeB *= bs[d];
        count *= dims[d];
    }
    // Host launches one core. Scalar stores therefore share no dirty cache
    // lines with another writer, including for an odd-sized final row.
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t rem = i, ia = 0, ib = 0;
        for (int d = 3; d >= 0; --d) {
            uint32_t coord = rem % dims[d];
            rem /= dims[d];
            ia += coord * strideA[d];
            ib += coord * strideB[d];
        }
        dst.SetValue(i, gcdHalf(a.GetValue(ia), b.GetValue(ib)));
    }
    DataCacheCleanAndInvalid<uint16_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(dst);
}

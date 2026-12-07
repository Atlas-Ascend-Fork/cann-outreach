#ifndef LOGADDEXP_H
#define LOGADDEXP_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "logaddexp_tiling_data.h"
#include "logaddexp_tiling_key.h"

namespace NsLogaddexp {

__aicore__ __attribute__((always_inline)) inline void InitVecNorm()
{
    set_atomic_none();
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
}

__aicore__ __attribute__((always_inline)) inline void CopyInF32(__ubuf__ float* dst, __gm__ float* src, uint32_t n)
{
    if ((n & 7U) == 0U) {
        copy_gm_to_ubuf((__ubuf__ void*)dst, (__gm__ void*)src, 0, 1, static_cast<uint16_t>(n >> 3), 0, 0);
    } else {
        uint8_t rpad = static_cast<uint8_t>((8U - (n & 7U)) & 7U);
        copy_gm_to_ubuf_align_b32((__ubuf__ void*)dst, (__gm__ void*)src, 0, 1, n * 4U, 0, rpad, 0, 0);
    }
}

__aicore__ __attribute__((always_inline)) inline void CopyOutF32(__gm__ float* dst, __ubuf__ float* src, uint32_t n)
{
    if ((n & 7U) == 0U) {
        copy_ubuf_to_gm((__gm__ void*)dst, (__ubuf__ void*)src, 0, 1, static_cast<uint16_t>(n >> 3), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32((__gm__ void*)dst, (__ubuf__ void*)src, 0, 1, n * 4U, 0, 0, 0, 0);
    }
}

__aicore__ __attribute__((always_inline)) inline void VecLogAddExpF32_4Buf(
    __ubuf__ float* dst,
    __ubuf__ float* x,
    __ubuf__ float* y,
    __ubuf__ float* tmax,
    __ubuf__ float* tmin,
    uint8_t rep)
{
    vmax(tmax, x, y, rep, 1, 1, 1, 8, 8, 8);
    vmin(tmin, x, y, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(x, tmin, tmax, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vexp(y, x, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(x, y, 1.0f, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vln(y, x, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(dst, tmax, y, rep, 1, 1, 1, 8, 8, 8);
}

__aicore__ inline void RunFp32SingleAligned(GM_ADDR x, GM_ADDR y, GM_ADDR z, __tiling_data_ptr__ LogaddexpTilingData* td)
{
    uint64_t meta = td->packedSmall;
    int64_t total = static_cast<int64_t>(meta & NsLogaddexpMeta::kTotalMask);
    int64_t bf = static_cast<int64_t>((meta >> NsLogaddexpMeta::kBfShift) & NsLogaddexpMeta::kBfMask);
    uint32_t stride = static_cast<uint32_t>((meta >> NsLogaddexpMeta::kStrideShift) & NsLogaddexpMeta::kStrideMask);
    int64_t off = bf * static_cast<int64_t>(get_block_idx());
    int64_t rem = total - off;
    if (rem <= 0) {
        return;
    }
    uint32_t n = static_cast<uint32_t>((rem > bf) ? bf : rem);
    uint16_t burst = static_cast<uint16_t>(n >> 3);
    uint8_t rep = static_cast<uint8_t>((n + 63U) >> 6);
    __ubuf__ float* bx = reinterpret_cast<__ubuf__ float*>(get_imm(0));
    __ubuf__ float* by = bx + stride;
    __ubuf__ float* bmax = by + stride;
    __ubuf__ float* bmin = bmax + stride;
    __gm__ float* xg = reinterpret_cast<__gm__ float*>(x) + off;
    __gm__ float* yg = reinterpret_cast<__gm__ float*>(y) + off;
    __gm__ float* zg = reinterpret_cast<__gm__ float*>(z) + off;

    copy_gm_to_ubuf((__ubuf__ void*)bx, (__gm__ void*)xg, 0, 1, burst, 0, 0);
    copy_gm_to_ubuf((__ubuf__ void*)by, (__gm__ void*)yg, 0, 1, burst, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    InitVecNorm();
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    VecLogAddExpF32_4Buf(bx, bx, by, bmax, bmin, rep);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm((__gm__ void*)zg, (__ubuf__ void*)bx, 0, 1, burst, 0, 0);
}

__aicore__ inline void RunFp32SingleTail(GM_ADDR x, GM_ADDR y, GM_ADDR z, __tiling_data_ptr__ LogaddexpTilingData* td)
{
    uint64_t meta = td->packedSmall;
    int64_t total = static_cast<int64_t>(meta & NsLogaddexpMeta::kTotalMask);
    int64_t bf = static_cast<int64_t>((meta >> NsLogaddexpMeta::kBfShift) & NsLogaddexpMeta::kBfMask);
    uint32_t stride = static_cast<uint32_t>((meta >> NsLogaddexpMeta::kStrideShift) & NsLogaddexpMeta::kStrideMask);
    int64_t off = bf * static_cast<int64_t>(get_block_idx());
    int64_t rem = total - off;
    if (rem <= 0) {
        return;
    }
    uint32_t n = static_cast<uint32_t>((rem > bf) ? bf : rem);
    uint8_t rep = static_cast<uint8_t>((n + 63U) >> 6);
    __ubuf__ float* bx = reinterpret_cast<__ubuf__ float*>(get_imm(0));
    __ubuf__ float* by = bx + stride;
    __ubuf__ float* bmax = by + stride;
    __ubuf__ float* bmin = bmax + stride;
    __gm__ float* xg = reinterpret_cast<__gm__ float*>(x) + off;
    __gm__ float* yg = reinterpret_cast<__gm__ float*>(y) + off;
    __gm__ float* zg = reinterpret_cast<__gm__ float*>(z) + off;

    CopyInF32(bx, xg, n);
    CopyInF32(by, yg, n);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    InitVecNorm();
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    VecLogAddExpF32_4Buf(bx, bx, by, bmax, bmin, rep);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    CopyOutF32(zg, bx, n);
}

template <bool PURE_ALIGNED>
__aicore__ __attribute__((always_inline)) inline void RunFp32Stagger2Impl(
    GM_ADDR x, GM_ADDR y, GM_ADDR z, __tiling_data_ptr__ LogaddexpTilingData* td)
{
    uint64_t meta = td->packedSmall;
    int64_t total = static_cast<int64_t>(meta & NsLogaddexpMeta::kTotalMask);
    int64_t bf = static_cast<int64_t>((meta >> NsLogaddexpMeta::kBfShift) & NsLogaddexpMeta::kBfMask);
    uint32_t stride = static_cast<uint32_t>((meta >> NsLogaddexpMeta::kStrideShift) & NsLogaddexpMeta::kStrideMask);
    uint32_t hARep = static_cast<uint32_t>((meta >> NsLogaddexpMeta::kAuxShift) & NsLogaddexpMeta::kAuxMask);
    int64_t off = bf * static_cast<int64_t>(get_block_idx());
    int64_t rem = total - off;
    if (rem <= 0) {
        return;
    }
    uint32_t n = static_cast<uint32_t>((rem > bf) ? bf : rem);
    uint32_t hA = hARep << 6;
    __ubuf__ float* base = reinterpret_cast<__ubuf__ float*>(get_imm(0));
    __ubuf__ float* xA = base;
    __ubuf__ float* yA = base + stride;
    __ubuf__ float* t0 = base + 2U * stride;
    __ubuf__ float* t1 = base + 3U * stride;
    __gm__ float* xg = reinterpret_cast<__gm__ float*>(x) + off;
    __gm__ float* yg = reinterpret_cast<__gm__ float*>(y) + off;
    __gm__ float* zg = reinterpret_cast<__gm__ float*>(z) + off;

    if (hA >= n) {
        uint8_t rep = static_cast<uint8_t>((n + 63U) >> 6);
        if constexpr (PURE_ALIGNED) {
            uint16_t burst = static_cast<uint16_t>(n >> 3);
            copy_gm_to_ubuf((__ubuf__ void*)xA, (__gm__ void*)xg, 0, 1, burst, 0, 0);
            copy_gm_to_ubuf((__ubuf__ void*)yA, (__gm__ void*)yg, 0, 1, burst, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            InitVecNorm();
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            VecLogAddExpF32_4Buf(xA, xA, yA, t0, t1, rep);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm((__gm__ void*)zg, (__ubuf__ void*)xA, 0, 1, burst, 0, 0);
        } else {
            CopyInF32(xA, xg, n);
            CopyInF32(yA, yg, n);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            InitVecNorm();
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            VecLogAddExpF32_4Buf(xA, xA, yA, t0, t1, rep);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            CopyOutF32(zg, xA, n);
        }
        return;
    }

    uint32_t hB = n - hA;
    uint32_t alB = (hB + 63U) & ~63U;
    __ubuf__ float* xB = base + 4U * stride;
    __ubuf__ float* yB = base + 5U * stride;

    uint16_t burstA = static_cast<uint16_t>(hA >> 3);
    uint8_t repA = static_cast<uint8_t>(hARep);
    uint8_t repB = static_cast<uint8_t>(alB >> 6);
    copy_gm_to_ubuf((__ubuf__ void*)xA, (__gm__ void*)xg, 0, 1, burstA, 0, 0);
    copy_gm_to_ubuf((__ubuf__ void*)yA, (__gm__ void*)yg, 0, 1, burstA, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if constexpr (PURE_ALIGNED) {
        uint16_t burstB = static_cast<uint16_t>(hB >> 3);
        copy_gm_to_ubuf((__ubuf__ void*)xB, (__gm__ void*)(xg + hA), 0, 1, burstB, 0, 0);
        copy_gm_to_ubuf((__ubuf__ void*)yB, (__gm__ void*)(yg + hA), 0, 1, burstB, 0, 0);
    } else {
        CopyInF32(xB, xg + hA, hB);
        CopyInF32(yB, yg + hA, hB);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    InitVecNorm();
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    VecLogAddExpF32_4Buf(xA, xA, yA, t0, t1, repA);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm((__gm__ void*)zg, (__ubuf__ void*)xA, 0, 1, burstA, 0, 0);

    pipe_barrier(PIPE_V);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    VecLogAddExpF32_4Buf(xB, xB, yB, t0, t1, repB);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    if constexpr (PURE_ALIGNED) {
        copy_ubuf_to_gm((__gm__ void*)(zg + hA), (__ubuf__ void*)xB, 0, 1, static_cast<uint16_t>(hB >> 3), 0, 0);
    } else {
        CopyOutF32(zg + hA, xB, hB);
    }
}

__aicore__ inline void RunFp32Stagger2Aligned(GM_ADDR x, GM_ADDR y, GM_ADDR z, __tiling_data_ptr__ LogaddexpTilingData* td)
{
    RunFp32Stagger2Impl<true>(x, y, z, td);
}

__aicore__ inline void RunFp32Stagger2Tail(GM_ADDR x, GM_ADDR y, GM_ADDR z, __tiling_data_ptr__ LogaddexpTilingData* td)
{
    RunFp32Stagger2Impl<false>(x, y, z, td);
}

template <bool PURE_ALIGNED>
__aicore__ __attribute__((always_inline)) inline void CopyInStreamF32(__ubuf__ float* dst, __gm__ float* src, uint32_t n)
{
    if constexpr (PURE_ALIGNED) {
        copy_gm_to_ubuf((__ubuf__ void*)dst, (__gm__ void*)src, 0, 1, static_cast<uint16_t>(n >> 3), 0, 0);
    } else {
        CopyInF32(dst, src, n);
    }
}

template <bool PURE_ALIGNED>
__aicore__ __attribute__((always_inline)) inline void CopyOutStreamF32(__gm__ float* dst, __ubuf__ float* src, uint32_t n)
{
    if constexpr (PURE_ALIGNED) {
        copy_ubuf_to_gm((__gm__ void*)dst, (__ubuf__ void*)src, 0, 1, static_cast<uint16_t>(n >> 3), 0, 0);
    } else {
        CopyOutF32(dst, src, n);
    }
}

template <bool PURE_ALIGNED>
__aicore__ __attribute__((always_inline)) inline void RunFp32Stream6Impl(
    GM_ADDR x, GM_ADDR y, GM_ADDR z, __tiling_data_ptr__ LogaddexpTilingData* td)
{
    uint64_t meta = td->packedSmall;
    int64_t total;
    int64_t bf;
    uint32_t ubf;
    uint32_t firstTile;
    uint32_t stride;
    if (meta != 0ULL) {
        total = static_cast<int64_t>(meta & NsLogaddexpMeta::kS6TotalMask);
        bf = static_cast<int64_t>((meta >> NsLogaddexpMeta::kS6BfShift) & NsLogaddexpMeta::kS6BfMask) << 7;
        firstTile = static_cast<uint32_t>((meta >> NsLogaddexpMeta::kS6FtShift) & NsLogaddexpMeta::kS6FtMask) << 7;
        ubf = static_cast<uint32_t>((meta >> NsLogaddexpMeta::kS6UbfShift) & NsLogaddexpMeta::kS6UbfMask) << 7;
        stride = ubf + 64U;
    } else {
        uint64_t fb = td->fallbackCfg;
        total = static_cast<int64_t>(td->totalNum);
        bf = static_cast<int64_t>(td->blockFactor);
        ubf = static_cast<uint32_t>(fb & 0xFFFFULL);
        firstTile = static_cast<uint32_t>((fb >> 16) & 0xFFFFULL);
        stride = static_cast<uint32_t>((fb >> 32) & 0xFFFFULL);
    }
    int64_t off = bf * static_cast<int64_t>(get_block_idx());
    int64_t rem = total - off;
    if (rem <= 0) {
        return;
    }
    int64_t blen = (rem > bf) ? bf : rem;
    __ubuf__ float* base = reinterpret_cast<__ubuf__ float*>(get_imm(0));
    __ubuf__ float* x0 = base;
    __ubuf__ float* y0 = base + stride;
    __ubuf__ float* t0 = base + 2U * stride;
    __ubuf__ float* t1 = base + 3U * stride;
    __ubuf__ float* x1 = base + 4U * stride;
    __ubuf__ float* y1 = base + 5U * stride;
    __gm__ float* xg = reinterpret_cast<__gm__ float*>(x) + off;
    __gm__ float* yg = reinterpret_cast<__gm__ float*>(y) + off;
    __gm__ float* zg = reinterpret_cast<__gm__ float*>(z) + off;

    uint32_t curLen = (firstTile > 0U && firstTile < ubf && blen > static_cast<int64_t>(firstTile))
        ? firstTile : ((blen > static_cast<int64_t>(ubf)) ? ubf : static_cast<uint32_t>(blen));
    CopyInStreamF32<PURE_ALIGNED>(x0, xg, curLen);
    CopyInStreamF32<PURE_ALIGNED>(y0, yg, curLen);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    InitVecNorm();

    uint16_t ubfBurst = static_cast<uint16_t>(ubf >> 3);
    uint8_t ubfRep = static_cast<uint8_t>(ubf >> 6);
    int64_t pos = 0;
    int64_t nextPos = static_cast<int64_t>(curLen);

    while (nextPos + 2LL * static_cast<int64_t>(ubf) <= blen) {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        copy_gm_to_ubuf((__ubuf__ void*)y1, (__gm__ void*)(yg + nextPos), 0, 1, ubfBurst, 0, 0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        copy_gm_to_ubuf((__ubuf__ void*)x1, (__gm__ void*)(xg + nextPos), 0, 1, ubfBurst, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        VecLogAddExpF32_4Buf(x0, x0, y0, t0, t1, static_cast<uint8_t>(curLen >> 6));
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm((__gm__ void*)(zg + pos), (__ubuf__ void*)x0, 0, 1, static_cast<uint16_t>(curLen >> 3), 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);

        pos = nextPos;
        nextPos += static_cast<int64_t>(ubf);

        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        copy_gm_to_ubuf((__ubuf__ void*)y0, (__gm__ void*)(yg + nextPos), 0, 1, ubfBurst, 0, 0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        copy_gm_to_ubuf((__ubuf__ void*)x0, (__gm__ void*)(xg + nextPos), 0, 1, ubfBurst, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        pipe_barrier(PIPE_V);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        VecLogAddExpF32_4Buf(x1, x1, y1, t0, t1, ubfRep);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        copy_ubuf_to_gm((__gm__ void*)(zg + pos), (__ubuf__ void*)x1, 0, 1, ubfBurst, 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        pipe_barrier(PIPE_V);

        pos = nextPos;
        curLen = ubf;
        nextPos += static_cast<int64_t>(ubf);
    }

    int64_t remNext = blen - nextPos;
    uint8_t curRep = static_cast<uint8_t>((curLen + 63U) >> 6);
    if (remNext <= 0) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        VecLogAddExpF32_4Buf(x0, x0, y0, t0, t1, curRep);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        CopyOutStreamF32<PURE_ALIGNED>(zg + pos, x0, curLen);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    } else if (remNext <= static_cast<int64_t>(ubf)) {
        uint32_t t1Len = static_cast<uint32_t>(remNext);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        CopyInStreamF32<PURE_ALIGNED>(y1, yg + nextPos, t1Len);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        CopyInStreamF32<PURE_ALIGNED>(x1, xg + nextPos, t1Len);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        VecLogAddExpF32_4Buf(x0, x0, y0, t0, t1, curRep);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        CopyOutStreamF32<PURE_ALIGNED>(zg + pos, x0, curLen);

        pipe_barrier(PIPE_V);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        VecLogAddExpF32_4Buf(x1, x1, y1, t0, t1, static_cast<uint8_t>((t1Len + 63U) >> 6));
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        CopyOutStreamF32<PURE_ALIGNED>(zg + nextPos, x1, t1Len);
    } else {
        uint32_t t2Len = static_cast<uint32_t>(remNext - static_cast<int64_t>(ubf));
        int64_t pos2 = nextPos + static_cast<int64_t>(ubf);

        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        copy_gm_to_ubuf((__ubuf__ void*)y1, (__gm__ void*)(yg + nextPos), 0, 1, ubfBurst, 0, 0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        copy_gm_to_ubuf((__ubuf__ void*)x1, (__gm__ void*)(xg + nextPos), 0, 1, ubfBurst, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        VecLogAddExpF32_4Buf(x0, x0, y0, t0, t1, curRep);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        CopyOutStreamF32<PURE_ALIGNED>(zg + pos, x0, curLen);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);

        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        CopyInStreamF32<PURE_ALIGNED>(y0, yg + pos2, t2Len);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        CopyInStreamF32<PURE_ALIGNED>(x0, xg + pos2, t2Len);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        pipe_barrier(PIPE_V);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        VecLogAddExpF32_4Buf(x1, x1, y1, t0, t1, ubfRep);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        copy_ubuf_to_gm((__gm__ void*)(zg + nextPos), (__ubuf__ void*)x1, 0, 1, ubfBurst, 0, 0);

        pipe_barrier(PIPE_V);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        VecLogAddExpF32_4Buf(x0, x0, y0, t0, t1, static_cast<uint8_t>((t2Len + 63U) >> 6));
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        CopyOutStreamF32<PURE_ALIGNED>(zg + pos2, x0, t2Len);
    }
}

__aicore__ inline void RunFp32Stream6Tail(GM_ADDR x, GM_ADDR y, GM_ADDR z, __tiling_data_ptr__ LogaddexpTilingData* td)
{
    RunFp32Stream6Impl<false>(x, y, z, td);
}

__aicore__ inline void RunFp32Stream6Aligned(GM_ADDR x, GM_ADDR y, GM_ADDR z, __tiling_data_ptr__ LogaddexpTilingData* td)
{
    RunFp32Stream6Impl<true>(x, y, z, td);
}

}

#endif

#pragma once
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clip_by_value_tiling_data.h"
#include "clip_by_value_tiling_key.h"

namespace NsClipByValue {
using namespace AscendC;

template<class T, uint32_t count>
__aicore__ inline void ProcessFixed(GM_ADDR xAddr, GM_ADDR loAddr, GM_ADDR hiAddr, GM_ADDR yAddr)
{
    constexpr uint32_t blocks = kElements / count;
    constexpr uint32_t bufferBytes = count * sizeof(T);
    static_assert(kElements % count == 0 && bufferBytes % 32 == 0);
    const uint32_t blockIdx = GetBlockIdx();
    if (GetBlockNum() != blocks || blockIdx >= blocks) {
        return;
    }

    InitSocState();
    const uint32_t offset = blockIdx * count;
    GlobalTensor<T> x, lo, hi, y;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(xAddr) + offset, count);
    lo.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(loAddr) + offset, count);
    hi.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(hiAddr) + offset, count);
    y.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(yAddr) + offset, count);

    // The fixed path processes one tile and owns these four disjoint UB regions.
    LocalTensor<T> xv(TPosition::VECIN, 0, count);
    LocalTensor<T> hv(TPosition::VECIN, bufferBytes, count);
    LocalTensor<T> lv(TPosition::VECIN, 2 * bufferBytes, count);
    LocalTensor<T> result(TPosition::VECOUT, 3 * bufferBytes, count);
    constexpr auto inputReady = static_cast<event_t>(0);
    constexpr auto outputReady = static_cast<event_t>(0);

    DataCopy(xv, x, count);
    DataCopy(hv, hi, count);
    DataCopy(lv, lo, count);
    SetFlag<HardEvent::MTE2_V>(inputReady);
    WaitFlag<HardEvent::MTE2_V>(inputReady);
    Min(result, xv, hv, count);
    PipeBarrier<PIPE_V>();
    Max(result, result, lv, count);
    SetFlag<HardEvent::V_MTE3>(outputReady);
    WaitFlag<HardEvent::V_MTE3>(outputReady);
    DataCopy(y, result, count);
}

template<class T>
class ClipByValue {
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> xQueue, loQueue, hiQueue;
    TQue<QuePosition::VECOUT, 1> outQueue;
    GlobalTensor<T> x, lo, hi, y;
    uint32_t length, tile;

public:
    __aicore__ inline bool Init(GM_ADDR xAddr, GM_ADDR loAddr, GM_ADDR hiAddr,
                                GM_ADDR yAddr, const ClipByValueTilingData* plan)
    {
        const auto blockIdx = static_cast<int64_t>(GetBlockIdx());
        const int64_t block = plan->blockFactor;
        if (plan->totalNum != kElements || block <= 0 || block > kElements ||
            plan->ubFactor <= 0 || plan->ubFactor > block) {
            return false;
        }
        const int64_t offset = blockIdx * block;
        const int64_t remaining = plan->totalNum - offset;
        if (remaining <= 0) {
            return false;
        }
        length = static_cast<uint32_t>(remaining < block ? remaining : block);
        tile = static_cast<uint32_t>(plan->ubFactor);
        x.SetGlobalBuffer((__gm__ T*)xAddr + offset, length);
        lo.SetGlobalBuffer((__gm__ T*)loAddr + offset, length);
        hi.SetGlobalBuffer((__gm__ T*)hiAddr + offset, length);
        y.SetGlobalBuffer((__gm__ T*)yAddr + offset, length);
        pipe.InitBuffer(xQueue, 1, tile * sizeof(T));
        pipe.InitBuffer(loQueue, 1, tile * sizeof(T));
        pipe.InitBuffer(hiQueue, 1, tile * sizeof(T));
        pipe.InitBuffer(outQueue, 1, tile * sizeof(T));
        return true;
    }

    __aicore__ inline void Process()
    {
        for (uint32_t start = 0; start < length; start += tile) {
            ProcessTile(start, length - start < tile ? length - start : tile);
        }
    }

private:
    __aicore__ inline void ProcessTile(uint32_t start, uint32_t count)
    {
        auto xv = xQueue.AllocTensor<T>();
        auto lv = loQueue.AllocTensor<T>();
        auto hv = hiQueue.AllocTensor<T>();
        DataCopy(xv, x[start], count);
        DataCopy(hv, hi[start], count);
        xQueue.EnQue(xv);
        hiQueue.EnQue(hv);
        DataCopy(lv, lo[start], count);
        loQueue.EnQue(lv);
        xv = xQueue.DeQue<T>();
        hv = hiQueue.DeQue<T>();
        auto result = outQueue.AllocTensor<T>();
        Min(result, xv, hv, count);
        lv = loQueue.DeQue<T>();
        PipeBarrier<PIPE_V>();
        Max(result, result, lv, count);
        outQueue.EnQue(result);
        xQueue.FreeTensor(xv);
        loQueue.FreeTensor(lv);
        hiQueue.FreeTensor(hv);
        result = outQueue.DeQue<T>();
        DataCopy(y[start], result, count);
        outQueue.FreeTensor(result);
    }
};
} // namespace NsClipByValue

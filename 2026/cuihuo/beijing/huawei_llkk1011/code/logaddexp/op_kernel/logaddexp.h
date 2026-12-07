#ifndef LOGADDEXP_H
#define LOGADDEXP_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "logaddexp_tiling_data.h"
#include "logaddexp_tiling_key.h"

namespace NsLogaddexp {

using namespace AscendC;

// 每个输入/输出队列的缓冲块数：2 表示 ping-pong double buffer
constexpr int32_t BUFFER_NUM = 2;

// 用于夹取 ±inf 的有限上界，取 float32 最大有限值 FLT_MAX。
// 夹取后 x - y 不会出现 inf - inf = NaN，从而无需掩码即可处理无穷边界。
constexpr float CLAMP_MAX = 3.402823466e+38F;

template <typename T>
class Logaddexp {
public:
    __aicore__ inline Logaddexp(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t gmOffset, int32_t currentNum);
    __aicore__ inline void Compute(int32_t currentNum);
    __aicore__ inline void CopyOut(int64_t gmOffset, int32_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueZ;
    TBuf<TPosition::VECCALC> tmpBuf;   // 计算临时量 t = exp(-|x-y'|)

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMY;
    GlobalTensor<T> outputGMZ;

    int64_t coreLength_ = 0;   // 当前核处理的总元素数
    int64_t coreOffset_ = 0;   // 当前核在全局张量中的起始偏移
    int64_t ubTileLength_ = 0; // 单次 UB 循环处理的元素数
};

template <typename T>
__aicore__ inline void Logaddexp<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* tilingData)
{
    // 多核均匀切分：第 i 个核长度 = base + (i < tail ? 1 : 0)，
    // 偏移 = i*base + min(i, tail)，余数分给前面的核。
    uint32_t blockIdx = GetBlockIdx();
    int64_t blockDim = tilingData->blockDim;
    if (static_cast<int64_t>(blockIdx) >= blockDim) {
        coreLength_ = 0;
        return;
    }
    int64_t base = tilingData->coreDataLength;
    int64_t tail = tilingData->tailCoreNum;
    int64_t idx = static_cast<int64_t>(blockIdx);
    coreLength_ = base + ((idx < tail) ? 1 : 0);
    coreOffset_ = idx * base + ((idx < tail) ? idx : tail);
    ubTileLength_ = tilingData->ubTileLength;

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), tilingData->totalLength);
    inputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), tilingData->totalLength);
    outputGMZ.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(z), tilingData->totalLength);

    // x、y、z 均为 BUFFER_NUM 块缓冲，实现 ping-pong；tmp 仅 1 块。
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubTileLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueY, BUFFER_NUM, ubTileLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueZ, BUFFER_NUM, ubTileLength_ * sizeof(T));
    pipe.InitBuffer(tmpBuf, ubTileLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyIn(int64_t gmOffset, int32_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> yLocal = inputQueueY.AllocTensor<T>();

    // DataCopyPad 支持任意元素数的块长（blockLen 以字节计），
    // 因此尾块不对齐时也不会越界读写。
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(xLocal, inputGMX[gmOffset], copyParams, padParams);
    DataCopyPad(yLocal, inputGMY[gmOffset], copyParams, padParams);

    inputQueueX.EnQue(xLocal);
    inputQueueY.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::Compute(int32_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = inputQueueY.DeQue<T>();
    LocalTensor<T> zLocal = outputQueueZ.AllocTensor<T>();
    LocalTensor<T> tmp = tmpBuf.Get<T>();

    // 稳定公式：z = m + ln(1 + t)，t = exp(-|x - y'|)，m = max(x, y)
    // m 先写入输出缓冲 zLocal（此处 y 仍为原始值），后续直接在其上累加
    Max(zLocal, xLocal, yLocal, currentNum);

    // 边界修正：把 y 夹到 [-FLT_MAX, FLT_MAX]，仅将 ±inf 映射为有限端点，
    // 有限值不受影响；随后 x - y' 不会再出现 inf - inf = NaN。
    // 由此 (同 +inf / 同 -inf) 会得到 t=0，最终 z = m = ±inf，符合 PyTorch 语义。
    Mins(yLocal, yLocal, T(CLAMP_MAX), currentNum);
    Maxs(yLocal, yLocal, T(-CLAMP_MAX), currentNum);

    // tmp = |x - y'|
    Sub(tmp, xLocal, yLocal, currentNum);
    Abs(tmp, tmp, currentNum);

    // tmp = exp(-|x - y'|)，指数始终 <= 0，不会上溢
    Muls(tmp, tmp, T(-1), currentNum);
    Exp(tmp, tmp, currentNum);

    // tmp = ln(1 + t)，t >= 0 且有限，ln 结果有限，不会出现 log(0) = -inf
    Adds(tmp, tmp, T(1), currentNum);
    Ln(tmp, tmp, currentNum);

    // z = m + ln(1 + t)
    Add(zLocal, zLocal, tmp, currentNum);

    outputQueueZ.EnQue(zLocal);
    inputQueueX.FreeTensor(xLocal);
    inputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyOut(int64_t gmOffset, int32_t currentNum)
{
    LocalTensor<T> zLocal = outputQueueZ.DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMZ[gmOffset], zLocal, copyParams);
    outputQueueZ.FreeTensor(zLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::Process()
{
    if (coreLength_ <= 0) {
        return;
    }
    // 单核内按 ubTileLength 分块循环，最后一块为尾块（可能不足且不对齐）
    for (int64_t progress = 0; progress < coreLength_; progress += ubTileLength_) {
        int64_t remain = coreLength_ - progress;
        int32_t currentNum = static_cast<int32_t>((remain > ubTileLength_) ? ubTileLength_ : remain);
        CopyIn(coreOffset_ + progress, currentNum);
        Compute(currentNum);
        CopyOut(coreOffset_ + progress, currentNum);
    }
}

} // namespace NsLogaddexp
#endif // LOGADDEXP_H

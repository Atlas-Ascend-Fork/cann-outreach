/*!
 * \file logaddexp.h
 * \brief Logaddexp 算子 kernel 类定义
 */

#ifndef LOGADDEXP_H
#define LOGADDEXP_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "logaddexp_tiling_data.h"
#include "logaddexp_tiling_key.h"

namespace NsLogaddexp {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t UB_ALIGN_BYTES = 32;

template <typename T>
class Logaddexp {
public:
    __aicore__ inline Logaddexp(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueZ;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMY;
    GlobalTensor<T> outputGMZ;

    int64_t totalNum_ = 0;
    int64_t blockFactor_ = 0;
    int64_t ubFactor_ = 0;
    int64_t blockLength_ = 0;
    // 本核 GM 基址与整块长度均 32B 对齐时，整块搬运才能走 DataCopy 快路径
    bool fastPath_ = false;
};

template <typename T>
__aicore__ inline void Logaddexp<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* tilingData)
{
    totalNum_ = tilingData->totalNum;
    blockFactor_ = tilingData->blockFactor;
    ubFactor_ = tilingData->ubFactor;

    // 每个核负责 [blockIdx * blockFactor, blockIdx * blockFactor + blockLength)，末核可能不满
    int64_t gmOffset = GetBlockIdx() * blockFactor_;
    blockLength_ = totalNum_ - gmOffset;
    if (blockLength_ < 0) {
        blockLength_ = 0;
    } else if (blockLength_ > blockFactor_) {
        blockLength_ = blockFactor_;
    }

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + gmOffset, blockLength_);
    inputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + gmOffset, blockLength_);
    outputGMZ.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(z) + gmOffset, blockLength_);

    // DataCopy 快路径要求 GM 地址与长度都 32B 对齐：
    // 基址 gmOffset 与块长 ubFactor 都对齐时，块内 progress 偏移自动保持对齐。
    // 循环外一次性判定，避免每块重复计算；不对齐时整块退化为 DataCopyPad 慢路径
    //（正确但慢，防御 tiling 传入未对齐的 blockFactor / ubFactor）。
    fastPath_ = ((gmOffset * static_cast<int64_t>(sizeof(T))) % UB_ALIGN_BYTES == 0) &&
                ((ubFactor_ * static_cast<int64_t>(sizeof(T))) % UB_ALIGN_BYTES == 0);

    uint32_t ubBytes = static_cast<uint32_t>(ubFactor_ * sizeof(T));
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubBytes);
    pipe.InitBuffer(inputQueueY, BUFFER_NUM, ubBytes);
    pipe.InitBuffer(outputQueueZ, BUFFER_NUM, ubBytes);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> yLocal = inputQueueY.AllocTensor<T>();
    const uint64_t byteSize = static_cast<uint64_t>(currentNum) * sizeof(T);
    // 尾块长度非 32 字节对齐时 DataCopy 会向下截断，必须用 DataCopyPad
    if (fastPath_ && byteSize % UB_ALIGN_BYTES == 0) {
        DataCopy(xLocal, inputGMX[progress], static_cast<uint32_t>(currentNum));
        DataCopy(yLocal, inputGMY[progress], static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(byteSize), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(xLocal, inputGMX[progress], copyParams, padParams);
        DataCopyPad(yLocal, inputGMY[progress], copyParams, padParams);
    }
    inputQueueX.EnQue(xLocal);
    inputQueueY.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = inputQueueY.DeQue<T>();
    LocalTensor<T> zLocal = outputQueueZ.AllocTensor<T>();

    uint32_t calCount = static_cast<uint32_t>(currentNum);

    // z = max + ln(1 + exp(-|x - y|))，稳定形式避免 exp 溢出。
    // min - max = -|x - y|，因此用 Min+Sub 取代 Sub+Abs+Muls，少一条向量指令，
    // 且中间结果直接在 xLocal 上原地迭代，无需额外临时 Tensor。
    Max(zLocal, xLocal, yLocal, calCount);
    Min(xLocal, xLocal, yLocal, calCount);
    Sub(xLocal, xLocal, zLocal, calCount);
    Exp(xLocal, xLocal, calCount);
    Adds(xLocal, xLocal, static_cast<T>(1), calCount);
    Ln(xLocal, xLocal, calCount);
    Add(zLocal, zLocal, xLocal, calCount);

    inputQueueX.FreeTensor(xLocal);
    inputQueueY.FreeTensor(yLocal);
    outputQueueZ.EnQue<T>(zLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> zLocal = outputQueueZ.DeQue<T>();
    const uint64_t byteSize = static_cast<uint64_t>(currentNum) * sizeof(T);
    if (fastPath_ && byteSize % UB_ALIGN_BYTES == 0) {
        DataCopy(outputGMZ[progress], zLocal, static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(byteSize), 0, 0, 0};
        DataCopyPad(outputGMZ[progress], zLocal, copyParams);
    }
    outputQueueZ.FreeTensor(zLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::Process()
{
    if (blockLength_ <= 0 || ubFactor_ <= 0) {
        return;
    }

    // 整块数与尾块长度一次算清：稳态循环体无乘法、无除法、无 TileNum 调用，
    // 尾块只走一次 Pad 慢路径。
    const int64_t fullNum = blockLength_ / ubFactor_;
    const int64_t tailNum = blockLength_ - fullNum * ubFactor_;
    const int64_t loopCount = fullNum + (tailNum > 0 ? 1 : 0);

    // 软件流水：先搬入第 0 块，之后每轮先预取下一块再计算当前块，
    // 让下一块的 MTE2 搬运与当前块的向量计算重叠（双缓冲队列提供空余 buffer）。
    CopyIn(0, fullNum > 0 ? ubFactor_ : tailNum);
    int64_t progress = 0;
    for (int64_t i = 0; i < loopCount; ++i) {
        if (i + 1 < loopCount) {
            CopyIn(progress + ubFactor_, i + 1 < fullNum ? ubFactor_ : tailNum);
        }
        Compute(i < fullNum ? ubFactor_ : tailNum);
        CopyOut(progress, i < fullNum ? ubFactor_ : tailNum);
        progress += ubFactor_;
    }
}

} // namespace NsLogaddexp
#endif // LOGADDEXP_H

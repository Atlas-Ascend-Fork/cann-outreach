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
// 每块数据同时占用 2 路输入队列 + 1 路输出队列（各 BUFFER_NUM 份）+ 1 份临时 TBuf
constexpr int64_t BUFFERS_PER_TILE = 3 * BUFFER_NUM + 1;
constexpr int64_t UB_LIMIT_BYTES = 192 * 1024;    // 910B 单核 UB 上限
constexpr int64_t UB_RESERVED_BYTES = 8 * 1024;   // 安全预留
constexpr int64_t MAX_TILE_ELEMS = 6144;          // 单次搬运上限（fp32 即 24KB）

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
    TBuf<QuePosition::VECCALC> tmpBuffer;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMY;
    GlobalTensor<T> outputGMZ;

    int64_t blockLength_ = 0;  // 本核处理的元素数
    int64_t tileLength_ = 0;   // 单次 UB 循环处理的元素数（32B 对齐）
};

template <typename T>
__aicore__ inline void Logaddexp<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* tilingData)
{
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
    const int64_t blockIdx = GetBlockIdx();
    const int64_t blockNum = GetBlockNum();
    const int64_t totalNum = tilingData->totalNum;
    const int64_t blockFactor = tilingData->blockFactor;

    // 本核起点：前 blockNum-1 个核各 blockFactor，尾核承接剩余（含非对齐尾元素）
    const int64_t startOffset = blockFactor * blockIdx;
    if (blockIdx == blockNum - 1) {
        blockLength_ = totalNum - startOffset;
    } else {
        blockLength_ = blockFactor;
        const int64_t remain = totalNum - startOffset;
        if (blockLength_ > remain) {
            blockLength_ = remain;
        }
    }
    if (blockLength_ < 0) {
        blockLength_ = 0;
    }

    inputGMX.SetGlobalBuffer((__gm__ T*)x + startOffset, blockLength_);
    inputGMY.SetGlobalBuffer((__gm__ T*)y + startOffset, blockLength_);
    outputGMZ.SetGlobalBuffer((__gm__ T*)z + startOffset, blockLength_);

    // tileLength 与 BUFFER_NUM 联动，并按 UB 上限收敛，保证 7 份缓冲区不越界
    constexpr int64_t elemsPerBlock = 32 / sizeof(T);
    int64_t tile = tilingData->ubFactor;
    if (tile <= 0) {
        tile = blockLength_ > 0 ? blockLength_ : 1;
    }
    int64_t maxTile = (UB_LIMIT_BYTES - UB_RESERVED_BYTES) / (static_cast<int64_t>(sizeof(T)) * BUFFERS_PER_TILE);
    maxTile = maxTile / elemsPerBlock * elemsPerBlock;
    if (maxTile > MAX_TILE_ELEMS) {
        maxTile = MAX_TILE_ELEMS;
    }
    if (maxTile < elemsPerBlock) {
        maxTile = elemsPerBlock;
    }
    if (tile > maxTile) {
        tile = maxTile;
    }
    if (tile < 1) {
        tile = 1;
    }
    tileLength_ = tile;

    const uint32_t bufBytes = static_cast<uint32_t>(((tileLength_ * static_cast<int64_t>(sizeof(T)) + 31) / 32) * 32);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, bufBytes);
    pipe.InitBuffer(inputQueueY, BUFFER_NUM, bufBytes);
    pipe.InitBuffer(outputQueueZ, BUFFER_NUM, bufBytes);
    pipe.InitBuffer(tmpBuffer, bufBytes);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> yLocal = inputQueueY.AllocTensor<T>();
    const int64_t offset = progress * tileLength_;
    const uint32_t bytes = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T)));

    if ((bytes & 31U) == 0U) {
        DataCopy(xLocal, inputGMX[offset], static_cast<uint32_t>(currentNum));
        DataCopy(yLocal, inputGMY[offset], static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = bytes;
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPadExtParams<T> padParams;
        padParams.isPad = false;
        DataCopyPad(xLocal, inputGMX[offset], copyParams, padParams);
        DataCopyPad(yLocal, inputGMY[offset], copyParams, padParams);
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
    LocalTensor<T> tmp = tmpBuffer.Get<T>();
    const int32_t count = static_cast<int32_t>(currentNum);

    // z = max(x, y) + ln(1 + exp(-|x - y|))
    Max(zLocal, xLocal, yLocal, count);
    Sub(tmp, xLocal, yLocal, count);
    Abs(tmp, tmp, count);
    Muls(tmp, tmp, static_cast<T>(-1.0f), count);
    Exp(tmp, tmp, count);
    Adds(tmp, tmp, static_cast<T>(1.0f), count);
    Ln(tmp, tmp, count);
    Add(zLocal, zLocal, tmp, count);

    inputQueueX.FreeTensor(xLocal);
    inputQueueY.FreeTensor(yLocal);
    outputQueueZ.EnQue<T>(zLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> zLocal = outputQueueZ.DeQue<T>();
    const int64_t offset = progress * tileLength_;
    const uint32_t bytes = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T)));

    if ((bytes & 31U) == 0U) {
        DataCopy(outputGMZ[offset], zLocal, static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = bytes;
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(outputGMZ[offset], zLocal, copyParams);
    }
    outputQueueZ.FreeTensor(zLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    const int64_t loopCount = (blockLength_ + tileLength_ - 1) / tileLength_;
    for (int64_t i = 0; i < loopCount - 1; ++i) {
        CopyIn(i, tileLength_);
        Compute(tileLength_);
        CopyOut(i, tileLength_);
    }
    // 尾块：长度可能非 32B 对齐，只处理有效元素
    const int64_t lastNum = blockLength_ - tileLength_ * (loopCount - 1);
    CopyIn(loopCount - 1, lastNum);
    Compute(lastNum);
    CopyOut(loopCount - 1, lastNum);
}

} // namespace NsLogaddexp
#endif // LOGADDEXP_H

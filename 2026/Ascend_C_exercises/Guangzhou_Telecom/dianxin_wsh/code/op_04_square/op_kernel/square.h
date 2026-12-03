/*!
 * \file square.h
 * \brief Square 算子 kernel 类定义
 */

#ifndef SQUARE_H
#define SQUARE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "square_tiling_data.h"
#include "square_tiling_key.h"

namespace NsSquare {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Square {
public:
    __aicore__ inline Square(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SquareTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t totalNum_ = 0;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Square<T>::Init(GM_ADDR x, GM_ADDR y, const SquareTilingData* tilingData)
{
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), tilingData->totalNum);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), tilingData->totalNum);

    // 每个队列 BUFFER_NUM 块，每块 ubFactor 个元素
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, tilingData->ubFactor * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, tilingData->ubFactor * sizeof(T));

    totalNum_    = tilingData->totalNum;
    blockLength_ = tilingData->blockFactor;
    ubLength_    = tilingData->ubFactor;
}

template <typename T>
__aicore__ inline void Square<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();

    // GM -> UB 方向：4 参重载，含 padParams
    // 连续数据 blockCount = 1；blockLen 单位为字节，支持非 32B 对齐尾块
    DataCopyExtParams copyParams{
        1,
        static_cast<uint32_t>(currentNum * sizeof(T)),
        0, 0, 0
    };
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(xLocal, inputGMX[progress], copyParams, padParams);

    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Square<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    // y = x * x：Mul 支持 dst 与 src 不同 buffer，src0/src1 同址连乘
    Mul(yLocal, xLocal, xLocal, static_cast<int32_t>(currentNum));

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Square<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();

    DataCopyExtParams copyParams{
        1,
        static_cast<uint32_t>(currentNum * sizeof(T)),
        0, 0, 0
    };

    // UB -> GM 方向：只有 3 参重载，不能传 DataCopyPadExtParams
    DataCopyPad(outputGMY[progress], yLocal, copyParams);

    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Square<T>::Process()
{
    int64_t blockIdx = GetBlockIdx();
    int64_t offset   = blockIdx * blockLength_;
    int64_t currentBlockLength = blockLength_;

    // 最后一个核可能不足 blockFactor
    if (offset + currentBlockLength > totalNum_) {
        currentBlockLength = totalNum_ - offset;
    }
    if (currentBlockLength <= 0) {
        return;
    }

    for (int64_t i = 0; i < currentBlockLength; i += ubLength_) {
        int64_t currentNum = ubLength_;
        if (i + currentNum > currentBlockLength) {
            currentNum = currentBlockLength - i;
        }
        CopyIn(offset + i, currentNum);
        Compute(currentNum);
        CopyOut(offset + i, currentNum);
    }
}

} // namespace NsSquare
#endif // SQUARE_H
/*!
 * \file exp.h
 * \brief Exp 算子 kernel 类定义
 */

#ifndef EXP_H
#define EXP_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "exp_tiling_data.h"
#include "exp_tiling_key.h"

namespace NsExp {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Exp {
public:
    __aicore__ inline Exp(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ExpTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue;

    GlobalTensor<T> inputGM;
    GlobalTensor<T> outputGM;

    int64_t blockLength = 0;
    int64_t tileLength = 0;
};

// TODO: 实现具体的 kernel 逻辑
template <typename T>
__aicore__ inline void Exp<T>::Init(GM_ADDR x, GM_ADDR y, const ExpTilingData* tilingData)
{
        if (tilingData->totalNum == 0) {
            this->blockLength = 0;
            return;
        }
        const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
        const int64_t begin = blockIdx * tilingData->blockFactor;
        int64_t remain = tilingData->totalNum - begin;
        if (remain < 0) {
            remain = 0;
        }
        this->blockLength = remain < tilingData->blockFactor ? remain : tilingData->blockFactor;
        this->tileLength = tilingData->ubFactor;

        inputGM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + begin, this->blockLength);
        outputGM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + begin, this->blockLength);
        pipe.InitBuffer(inputQueue, BUFFER_NUM, this->tileLength * sizeof(T));
        pipe.InitBuffer(outputQueue, BUFFER_NUM, this->tileLength * sizeof(T));
}

template <typename T>
__aicore__ inline void Exp<T>::CopyIn(int64_t progress, int64_t currentNum)
{
        LocalTensor<T> xLocal = inputQueue.AllocTensor<T>();
        // MTE 要求 32B 对齐; 对齐块走快速 DataCopy, 尾块走 Pad 防越界
        if ((currentNum * sizeof(T)) % 32 == 0) {
            DataCopy(xLocal, inputGM[progress * this->tileLength], currentNum);
        } else {
            DataCopyExtParams params{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
            DataCopyPad(xLocal, inputGM[progress * this->tileLength], params, padParams);
        }
        inputQueue.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Exp<T>::Compute(int64_t currentNum)
{
        LocalTensor<T> xLocal = inputQueue.DeQue<T>();
        LocalTensor<T> yLocal = outputQueue.AllocTensor<T>();
        AscendC::Exp(yLocal, xLocal, currentNum);
        outputQueue.EnQue(yLocal);
        inputQueue.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Exp<T>::CopyOut(int64_t progress, int64_t currentNum)
{
        LocalTensor<T> yLocal = outputQueue.DeQue<T>();
        if ((currentNum * sizeof(T)) % 32 == 0) {
            DataCopy(outputGM[progress * this->tileLength], yLocal, currentNum);
        } else {
            DataCopyExtParams params{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
            DataCopyPad(outputGM[progress * this->tileLength], yLocal, params);
        }
        outputQueue.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Exp<T>::Process()
{
        if (this->blockLength <= 0) {
            return;
        }
        const int64_t loopCount = (this->blockLength + this->tileLength - 1) / this->tileLength;
        for (int64_t i = 0; i < loopCount; ++i) {
            int64_t currentLength = this->blockLength - i * this->tileLength;
            currentLength = currentLength < this->tileLength ? currentLength : this->tileLength;
            CopyIn(i, currentLength);
            Compute(currentLength);
            CopyOut(i, currentLength);
        }
}

} // namespace NsExp
#endif // EXP_H

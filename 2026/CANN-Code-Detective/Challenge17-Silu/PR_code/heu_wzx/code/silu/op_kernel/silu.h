/*!
 * \file silu.h
 * \brief Silu 算子 kernel 类定义
 */

#ifndef SILU_H
#define SILU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "silu_tiling_data.h"
#include "silu_tiling_key.h"

namespace NsSilu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1;

template <typename T>
class Silu {
public:
    __aicore__ inline Silu(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> qX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> qY;
    TBuf<QuePosition::VECCALC> tmp, floatX;

    GlobalTensor<T> gmX;
    GlobalTensor<T> gmY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

// TODO: 实现具体的 kernel 逻辑
template <typename T>
__aicore__ inline void Silu<T>::Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData)
{
    // TODO: 实现 Init 逻辑
    blockLength_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    int start = blockLength_ * GetBlockIdx();
    gmX.SetGlobalBuffer((__gm__ T*)x + start, blockLength_);
    gmY.SetGlobalBuffer((__gm__ T*)y + start, blockLength_);
    // ========
    pipe.InitBuffer(qX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(qY, BUFFER_NUM, ubLength_ * sizeof(T));
    // ========
    pipe.InitBuffer(tmp, ubLength_ * sizeof(float));
    if constexpr (std::is_same_v<T, half>)
        pipe.InitBuffer(floatX, ubLength_ * sizeof(float));
}

template <typename T>
__aicore__ inline void Silu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    auto localX = qX.AllocTensor<T>();
    DataCopy(localX, gmX[progress], currentNum);
    qX.EnQue(localX);
}

template <typename T>
__aicore__ inline void Silu<T>::Compute(int64_t currentNum)
{
    /**
     * x / (1 + e^(-x))
     */
    auto localX = qX.DeQue<T>();
    auto localY = qY.AllocTensor<T>();
    auto localTmp = tmp.Get<float>();
    
    if constexpr (std::is_same_v<T, half>) {
        auto localFloatX = floatX.Get<float>();
        Cast(localFloatX, localX, RoundMode::CAST_NONE, currentNum); // x
        Muls<float>(localTmp, localFloatX, -1, currentNum); // -x
        Exp(localTmp, localTmp, currentNum); // exp(-x)
        Adds<float>(localTmp, localTmp, 1, currentNum); // 1 + exp(-x)
        Div(localFloatX, localFloatX, localTmp, currentNum); // y = x / (1 + exp(-x))
        Cast(localY, localFloatX, RoundMode::CAST_FLOOR, currentNum);
    } else {
        Muls<T>(localTmp, localX, -1, currentNum); // -x
        Exp(localTmp, localTmp, currentNum); // exp(-x)
        Adds<float>(localTmp, localTmp, 1, currentNum); // 1 + exp(-x)
        Div(localY, localX, localTmp, currentNum); // y = x / (1 + exp(-x))
    }
    qY.EnQue(localY);
    qX.FreeTensor(localX);
}

template <typename T>
__aicore__ inline void Silu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyOut 逻辑
    auto localY = qY.DeQue<T>();
    DataCopy(gmY[progress], localY, currentNum);
    qY.FreeTensor(localY);
}

template <typename T>
__aicore__ inline void Silu<T>::Process()
{
    // TODO: 实现 Process 逻辑
    for(int64_t i = 0; i < blockLength_; i += ubLength_) {
        int64_t currentNum = i + ubLength_ >= blockLength_ ? blockLength_ - i : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsSilu
#endif // SILU_H

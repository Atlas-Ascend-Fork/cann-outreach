/*!
 * \file less_equal.h
 * \brief LessEqual 算子 kernel 类定义
 */

#ifndef LESSEQUAL_H
#define LESSEQUAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"

namespace NsLessEqual {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class LessEqual {
public:
    __aicore__ inline LessEqual(){};

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inX1, inX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outY;
    TBuf<QuePosition::VECCALC> pred, ones;

    GlobalTensor<T> gmX1, gmX2;
    GlobalTensor<int8_t> gmY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

// TODO: 实现具体的 kernel 逻辑
template <typename T>
__aicore__ inline void LessEqual<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
{
    // TODO: 实现 Init 逻辑
    blockLength_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    int start = GetBlockIdx() * blockLength_;
    gmX1.SetGlobalBuffer((__gm__ T*)x1 + start, blockLength_);
    gmX2.SetGlobalBuffer((__gm__ T*)x2 + start, blockLength_);
    gmY.SetGlobalBuffer((__gm__ int8_t*)y + start, blockLength_);
    pipe.InitBuffer(inX1, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inX2, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outY, BUFFER_NUM, ubLength_ * sizeof(int8_t));
    pipe.InitBuffer(pred, ubLength_ / 8); // 保存 compare 输出的压缩结果
    pipe.InitBuffer(ones, ubLength_ * sizeof(T));     // 用于 select 使用
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyIn 逻辑
    LocalTensor<T> localX1 = inX1.AllocTensor<T>();
    LocalTensor<T> localX2 = inX2.AllocTensor<T>();
    DataCopy(localX1, gmX1[progress], ubLength_);
    DataCopy(localX2, gmX2[progress], ubLength_);
    inX1.EnQue(localX1);
    inX2.EnQue(localX2);
    AscendC::Duplicate<T>(ones.Get<T>(), 1, ubLength_);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Compute(int64_t currentNum)
{
    // TODO: 实现 Compute 逻辑
    auto localX1 = inX1.DeQue<T>();
    auto localX2 = inX2.DeQue<T>();
    auto localY  = outY.AllocTensor<int8_t>();
    auto cmp     = pred.Get<uint8_t>();
    auto one     = ones.Get<T>();
    AscendC::Compare(cmp, localX1, localX2, AscendC::CMPMODE::LE, currentNum);
    AscendC::Select(localX1, cmp, one, static_cast<T>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, currentNum);
    /**
     * 类型转换
     * T => int8_t
     * half 可直接转
     * float 需转为 half
     */
    if constexpr (std::is_same_v<T, half>) {
        AscendC::Cast(localY, localX1, RoundMode::CAST_RINT, currentNum);
    } else {
        auto halfTmp = localX2.template ReinterpretCast<half>();
        AscendC::Cast(halfTmp, localX1, RoundMode::CAST_RINT, currentNum);
        AscendC::Cast(localY, halfTmp,  RoundMode::CAST_RINT, currentNum);
    }
    outY.EnQue(localY);
    inX1.FreeTensor(localX1);
    inX2.FreeTensor(localX2);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyOut 逻辑
    auto localY = outY.DeQue<int8_t>();
    DataCopy(gmY[progress], localY, currentNum);
    outY.FreeTensor(localY);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Process()
{
    // TODO: 实现 Process 逻辑
    for(int i = 0; i < blockLength_; i += ubLength_) {
        int sz = i + ubLength_ >= blockLength_ ? blockLength_ - i : ubLength_;
        CopyIn(i, sz);
        Compute(sz);
        CopyOut(i, sz);
    }
}

} // namespace NsLessEqual
#endif // LESSEQUAL_H

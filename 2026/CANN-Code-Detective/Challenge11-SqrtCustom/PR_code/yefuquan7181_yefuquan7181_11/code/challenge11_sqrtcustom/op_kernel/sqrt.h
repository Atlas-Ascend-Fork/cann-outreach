/*!
 * \file sqrt.h
 * \brief Sqrt 算子 kernel 类定义
 *
 *   y = sqrt(x)，约定输入 x >= 0
 *
 * 单输入单输出，双缓冲队列；half 输入先升到 float32 计算，
 * 结果只做一次向下取整回写，避免半精度反复舍入带来的精度损失。
 */

#ifndef SQRT_H
#define SQRT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "sqrt_tiling_data.h"
#include "sqrt_tiling_key.h"

namespace NsSqrt {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Sqrt {
public:
    __aicore__ inline Sqrt(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SqrtTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    // float32 临时缓冲：half 输入时用于升精度计算
    TBuf<TPosition::VECCALC> calcBuf;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t totalNum_ = 0;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int64_t offset_ = 0;
    int64_t myCount_ = 0;
};

template <typename T>
__aicore__ inline void Sqrt<T>::Init(GM_ADDR x, GM_ADDR y, const SqrtTilingData* tilingData)
{
    totalNum_ = tilingData->totalNum;
    blockLength_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;

    // 空 tensor：不下发任何搬运，Process() 空转
    if (totalNum_ <= 0) {
        myCount_ = 0;
        return;
    }

    // 退化 tiling 兜底（此处 totalNum_ > 0，不会凭空造出元素）
    if (blockLength_ < 1) {
        blockLength_ = totalNum_;
    }
    if (ubLength_ < 1) {
        ubLength_ = 1;
    }
    if (ubLength_ > blockLength_) {
        ubLength_ = blockLength_;
    }

    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    offset_ = blockIdx * blockLength_;
    myCount_ = totalNum_ - offset_;
    if (myCount_ > blockLength_) {
        myCount_ = blockLength_;
    }
    if (myCount_ < 0) {
        myCount_ = 0;
    }

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), static_cast<uint32_t>(totalNum_));
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), static_cast<uint32_t>(totalNum_));

    // 32B 对齐：DataCopyPad 会给每块尾部补零，队列 slot 必须按 32B 向上取整，
    // 否则最后一块的尾部补齐会越过本 slot 写到相邻缓冲。
    const uint32_t elemBytes = static_cast<uint32_t>(sizeof(T));
    const int64_t rawSlotBytes = ubLength_ * static_cast<int64_t>(elemBytes);
    const uint32_t slotBytes = static_cast<uint32_t>(((rawSlotBytes + 31) / 32) * 32);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, slotBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, slotBytes);

    // float32 临时缓冲（仅 half 路径使用），同样 32B 对齐
    const int64_t rawTileBytes = ubLength_ * static_cast<int64_t>(sizeof(float));
    const uint32_t tileBytes = static_cast<uint32_t>(((rawTileBytes + 31) / 32) * 32);
    if constexpr (sizeof(T) == 2) {
        pipe.InitBuffer(calcBuf, tileBytes);
    }
}

template <typename T>
__aicore__ inline void Sqrt<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    const uint32_t bytes = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T)));
    DataCopyExtParams copyParams{1, bytes, 0, 0, 0};
    DataCopyPadExtParams<T> padParams{true, 0, 0, 0};

    LocalTensor<T> a = inputQueueX.AllocTensor<T>();
    DataCopyPad(a, inputGMX[offset_ + progress], copyParams, padParams);
    inputQueueX.EnQue<T>(a);
}

template <typename T>
__aicore__ inline void Sqrt<T>::Compute(int64_t currentNum)
{
    const int32_t cnt = static_cast<int32_t>(currentNum);

    LocalTensor<T> a = inputQueueX.DeQue<T>();
    LocalTensor<T> y = outputQueueY.AllocTensor<T>();

    if constexpr (sizeof(T) == 2) {
        // half 路径：升到 float32 求开方，只回写时取整一次
        LocalTensor<float> f = calcBuf.Get<float>();
        Cast(f, a, RoundMode::CAST_NONE, cnt);
        // 显式限定 AscendC 命名空间：类名 Sqrt 会遮蔽同名矢量指令
        AscendC::Sqrt(f, f, cnt);
        Cast(y, f, RoundMode::CAST_NONE, cnt);
    } else {
        // float32 路径：直接原地计算
        LocalTensor<float> fa = a.template ReinterpretCast<float>();
        LocalTensor<float> fy = y.template ReinterpretCast<float>();
        AscendC::Sqrt(fy, fa, cnt);
    }

    inputQueueX.FreeTensor(a);
    outputQueueY.EnQue<T>(y);
}

template <typename T>
__aicore__ inline void Sqrt<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> y = outputQueueY.DeQue<T>();
    DataCopyExtParams outParams{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPad(outputGMY[offset_ + progress], y, outParams);
    outputQueueY.FreeTensor(y);
}

template <typename T>
__aicore__ inline void Sqrt<T>::Process()
{
    for (int64_t r = 0; r < myCount_; r += ubLength_) {
        int64_t cur = myCount_ - r;
        if (cur > ubLength_) {
            cur = ubLength_;
        }
        CopyIn(r, cur);
        Compute(cur);
        CopyOut(r, cur);
    }
}

} // namespace NsSqrt
#endif // SQRT_H

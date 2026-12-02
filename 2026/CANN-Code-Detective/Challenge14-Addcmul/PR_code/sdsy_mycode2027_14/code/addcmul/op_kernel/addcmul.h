/*!
 * \file addcmul.h
 * \brief Addcmul 算子 kernel 类定义
 *
 * 计算公式：y[i] = input[i] + value * x1[i] * x2[i]
 * 三段式流水：CopyIn（三路 GM -> UB）-> Compute（Mul/Mul/Add + Duplicate）-> CopyOut（UB -> GM）
 */

#ifndef ADDCMUL_H
#define ADDCMUL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"

#include <type_traits>

namespace NsAddcmul {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
// UB 单块字节数，用于判断 DataCopy 是否需要走非对齐搬移
constexpr int64_t UB_BLOCK_BYTES = 32;

template <typename T>
class Addcmul {
public:
    __aicore__ inline Addcmul(){};

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyInTile(
        const LocalTensor<T>& dstLocal, const GlobalTensor<T>& srcGlobal, int64_t offset, int64_t currentNum);
    __aicore__ inline void CopyOutTile(
        const GlobalTensor<T>& dstGlobal, const LocalTensor<T>& srcLocal, int64_t offset, int64_t currentNum);

private:
    TPipe pipe;
    // 三条输入队列：input / x1 / x2，各自独立双缓冲
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> x1Queue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> x2Queue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue_;

    // 临时计算 Tensor（统一用 float 承载中间结果，fp16 输入也保证精度）
    TBuf<TPosition::VECCALC> tmpBuf1_;
    TBuf<TPosition::VECCALC> tmpBuf2_;

    GlobalTensor<T> inputGM_;
    GlobalTensor<T> x1GM_;
    GlobalTensor<T> x2GM_;
    GlobalTensor<T> outputGM_;

    int64_t blockLength_ = 0;  // 本核实际处理的元素数（尾核可能小于 blockFactor）
    int64_t ubLength_ = 0;     // 单次 UB 循环处理的元素数
    float value_ = 1.0f;       // 标量属性 value
};

template <typename T>
__aicore__ inline void Addcmul<T>::Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                        const AddcmulTilingData* tilingData)
{
    blockLength_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    value_ = tilingData->value;

    // 三路输入与一路输出按核切分：第 blockIdx 个核对齐到 blockFactor * blockIdx
    int64_t gmOffset = tilingData->blockFactor * static_cast<int64_t>(GetBlockIdx());
    int64_t leftNum = tilingData->totalNum - gmOffset;
    if (leftNum < 0) {
        leftNum = 0;
    }
    blockLength_ = (leftNum < blockLength_) ? leftNum : blockLength_;

    uint32_t gmBufferSize = static_cast<uint32_t>((blockLength_ > 0) ? blockLength_ : 1);
    inputGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input) + gmOffset, gmBufferSize);
    x1GM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + gmOffset, gmBufferSize);
    x2GM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + gmOffset, gmBufferSize);
    outputGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + gmOffset, gmBufferSize);

    // 空 Tensor 或非法 tiling：本核无任务，不申请 UB
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }

    // 每条队列 BUFFER_NUM 块，每块 ubLength_ 个元素
    uint32_t tileByteSize = static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(T)));
    pipe.InitBuffer(inputQueue_, BUFFER_NUM, tileByteSize);
    pipe.InitBuffer(x1Queue_, BUFFER_NUM, tileByteSize);
    pipe.InitBuffer(x2Queue_, BUFFER_NUM, tileByteSize);
    pipe.InitBuffer(outputQueue_, BUFFER_NUM, tileByteSize);
    // 两块临时 Tensor 按 float 申请（fp32 直接计算，fp16 先升精度再计算）
    uint32_t tmpByteSize = static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(float)));
    pipe.InitBuffer(tmpBuf1_, tmpByteSize);
    pipe.InitBuffer(tmpBuf2_, tmpByteSize);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyInTile(
    const LocalTensor<T>& dstLocal, const GlobalTensor<T>& srcGlobal, int64_t offset, int64_t currentNum)
{
    if ((currentNum * static_cast<int64_t>(sizeof(T))) % UB_BLOCK_BYTES == 0) {
        DataCopy(dstLocal, srcGlobal[offset], static_cast<int32_t>(currentNum));
    } else {
        // 尾块不满足 32B 对齐时用 DataCopyPad，避免越界读写
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(dstLocal, srcGlobal[offset], copyParams, padParams);
    }
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOutTile(
    const GlobalTensor<T>& dstGlobal, const LocalTensor<T>& srcLocal, int64_t offset, int64_t currentNum)
{
    if ((currentNum * static_cast<int64_t>(sizeof(T))) % UB_BLOCK_BYTES == 0) {
        DataCopy(dstGlobal[offset], srcLocal, static_cast<int32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(dstGlobal[offset], srcLocal, copyParams);
    }
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    int64_t offset = progress * ubLength_;

    LocalTensor<T> inputLocal = inputQueue_.AllocTensor<T>();
    LocalTensor<T> x1Local = x1Queue_.AllocTensor<T>();
    LocalTensor<T> x2Local = x2Queue_.AllocTensor<T>();

    CopyInTile(inputLocal, inputGM_, offset, currentNum);
    CopyInTile(x1Local, x1GM_, offset, currentNum);
    CopyInTile(x2Local, x2GM_, offset, currentNum);

    inputQueue_.EnQue(inputLocal);
    x1Queue_.EnQue(x1Local);
    x2Queue_.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> inputLocal = inputQueue_.DeQue<T>();
    LocalTensor<T> x1Local = x1Queue_.DeQue<T>();
    LocalTensor<T> x2Local = x2Queue_.DeQue<T>();
    LocalTensor<T> outputLocal = outputQueue_.AllocTensor<T>();

    LocalTensor<float> tmp1 = tmpBuf1_.Get<float>();
    LocalTensor<float> tmp2 = tmpBuf2_.Get<float>();
    int32_t calCount = static_cast<int32_t>(currentNum);

    if constexpr (std::is_same<T, float>::value) {
        // float：tmp1 = x1 * x2；tmp2 = value；tmp1 = tmp1 * tmp2；y = input + tmp1
        Mul(tmp1, x1Local, x2Local, calCount);
        Duplicate(tmp2, value_, calCount);
        Mul(tmp1, tmp1, tmp2, calCount);
        Add(outputLocal, inputLocal, tmp1, calCount);
    } else {
        // half / bfloat16：升精度到 float 计算，最后一次性转回原 dtype，避免中间结果精度损失
        Cast(tmp1, x1Local, RoundMode::CAST_NONE, calCount);
        Cast(tmp2, x2Local, RoundMode::CAST_NONE, calCount);
        Mul(tmp1, tmp1, tmp2, calCount);
        Duplicate(tmp2, value_, calCount);
        Mul(tmp1, tmp1, tmp2, calCount);
        Cast(tmp2, inputLocal, RoundMode::CAST_NONE, calCount);
        Add(tmp1, tmp1, tmp2, calCount);
        Cast(outputLocal, tmp1, RoundMode::CAST_RINT, calCount);
    }

    outputQueue_.EnQue(outputLocal);

    inputQueue_.FreeTensor(inputLocal);
    x1Queue_.FreeTensor(x1Local);
    x2Queue_.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> outputLocal = outputQueue_.DeQue<T>();
    CopyOutTile(outputGM_, outputLocal, progress * ubLength_, currentNum);
    outputQueue_.FreeTensor(outputLocal);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }
    // 本核负责 blockLength_ 个元素，按 ubLength_ 分块循环
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = blockLength_ - i * ubLength_;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsAddcmul
#endif // ADDCMUL_H

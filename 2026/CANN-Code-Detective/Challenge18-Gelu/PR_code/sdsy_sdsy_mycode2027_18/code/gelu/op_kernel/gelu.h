/*!
 * \file gelu.h
 * \brief Gelu 算子 kernel 类定义
 *
 * 计算公式（tanh 近似）：
 *   y = 0.5 * x * (1 + tanh(0.7978845608 * (x + 0.044715 * x^3)))
 * 三段式流水：CopyIn（GM -> UB）-> Compute（向量指令）-> CopyOut（UB -> GM）
 *
 * 精度与性能要点：
 *   1. fp32 直接在输出队列缓冲上计算，不额外申请 VECCALC 临时 Tensor。
 *   2. fp16/bf16 先升到 fp32 再算，最后用 CAST_RINT 一次性转回：
 *      16 位原生向量指令精度不足，升精度可把误差压到 1e-7 量级。
 *   3. 保留双缓冲队列，使多 tile 场景下搬运与计算重叠。
 */

#ifndef GELU_H
#define GELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "gelu_tiling_data.h"
#include "gelu_tiling_key.h"

#include <type_traits>

namespace NsGelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
// DataCopy 要求的 UB 块对齐字节数
constexpr int64_t UB_BLOCK_BYTES = 32;

// Gelu 全链路复合：dst/scratch 均为 fp32，x 为 fp32 输入（可原地复用）
//   y = 0.5 * x * (1 + tanh(0.7978845608 * (x + 0.044715 * x^3)))
__aicore__ inline void GeluFp32(const LocalTensor<float>& dst, const LocalTensor<float>& x,
                                const LocalTensor<float>& scr, int32_t n)
{
    constexpr float C_CUBIC = 0.044715f;
    constexpr float C_SQRT2PI = 0.7978845608f;
    Mul(scr, x, x, n);                 // scr = x^2
    Mul(scr, scr, x, n);               // scr = x^3
    Muls(scr, scr, C_CUBIC, n);        // scr = 0.044715*x^3
    Add(scr, scr, x, n);               // scr = x + 0.044715*x^3
    Muls(scr, scr, C_SQRT2PI, n);      // scr = sqrt(2/pi)*(...)
    Tanh(dst, scr, n);                 // dst = tanh(...)
    Adds(dst, dst, 1.0f, n);           // dst = 1 + tanh(...)
    Mul(dst, dst, x, n);               // dst = x*(1+tanh)
    Muls(dst, dst, 0.5f, n);           // dst = 0.5*x*(...)
}

template <typename T>
class Gelu {
public:
    __aicore__ inline Gelu(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyInTile(const LocalTensor<T>& dstLocal, int64_t offset, int64_t currentNum);
    __aicore__ inline void CopyOutTile(const LocalTensor<T>& srcLocal, int64_t offset, int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    // 16 位类型的升精度临时缓冲（fp32 实例不申请，节省 UB）
    // tmp1: x 的 fp32 副本；tmp2: 中间量 x^3/多项式；tmp3: tanh 输出（保证 Tanh 的 src/dst 不重叠）
    TBuf<TPosition::VECCALC> tmpBuf1_;
    TBuf<TPosition::VECCALC> tmpBuf2_;
    TBuf<TPosition::VECCALC> tmpBuf3_;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;  // 本核实际处理的元素数（尾核可能小于 blockFactor）
    int64_t ubLength_ = 0;     // 单次 UB 循环处理的元素数
};

template <typename T>
__aicore__ inline void Gelu<T>::Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData)
{
    int64_t gmOffset = tilingData->blockFactor * static_cast<int64_t>(GetBlockIdx());
    int64_t leftNum = tilingData->totalNum - gmOffset;
    if (leftNum < 0) {
        leftNum = 0;
    }
    blockLength_ = tilingData->blockFactor;
    blockLength_ = (leftNum < blockLength_) ? leftNum : blockLength_;
    ubLength_ = tilingData->ubFactor;

    uint32_t gmBufferSize = static_cast<uint32_t>((blockLength_ > 0) ? blockLength_ : 1);
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + gmOffset, gmBufferSize);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + gmOffset, gmBufferSize);

    // 空 Tensor 或非法 tiling：本核无任务，不申请 UB
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }

    uint32_t tileByteSize = static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(T)));
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, tileByteSize);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, tileByteSize);
    // fp32 路径需要 1 块 fp32 临时缓冲做 x^3 等中间量；16 位路径需要 3 块（x_fp32 + 工作区 + tanh 输出）
    pipe.InitBuffer(tmpBuf1_, static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(float))));
    if constexpr (!std::is_same<T, float>::value) {
        pipe.InitBuffer(tmpBuf2_, static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(float))));
        pipe.InitBuffer(tmpBuf3_, static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(float))));
    }
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyInTile(const LocalTensor<T>& dstLocal, int64_t offset, int64_t currentNum)
{
    if ((currentNum * static_cast<int64_t>(sizeof(T))) % UB_BLOCK_BYTES == 0) {
        DataCopy(dstLocal, inputGMX[offset], static_cast<int32_t>(currentNum));
    } else {
        // 尾块不满足 32B 对齐：用 DataCopyPad 避免越界
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(dstLocal, inputGMX[offset], copyParams, padParams);
    }
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyOutTile(const LocalTensor<T>& srcLocal, int64_t offset, int64_t currentNum)
{
    if ((currentNum * static_cast<int64_t>(sizeof(T))) % UB_BLOCK_BYTES == 0) {
        DataCopy(outputGMY[offset], srcLocal, static_cast<int32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGMY[offset], srcLocal, copyParams);
    }
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    CopyInTile(xLocal, progress * ubLength_, currentNum);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    int32_t calCount = static_cast<int32_t>(currentNum);

    if constexpr (std::is_same<T, float>::value) {
        // fp32：xLocal 即 fp32 输入，用 tmpBuf1_ 做中间量
        LocalTensor<float> scr = tmpBuf1_.Get<float>();
        GeluFp32(yLocal, xLocal, scr, calCount);
    } else {
        // fp16 / bf16：升 fp32 计算再一次性转回，保证精度
        LocalTensor<float> xf = tmpBuf1_.Get<float>();
        LocalTensor<float> work = tmpBuf2_.Get<float>();
        LocalTensor<float> dstf = tmpBuf3_.Get<float>();
        Cast(xf, xLocal, RoundMode::CAST_NONE, calCount);
        // dst/scr/x 三块 fp32 缓冲互不重叠，避免 Tanh 原地读写
        GeluFp32(dstf, xf, work, calCount);
        Cast(yLocal, dstf, RoundMode::CAST_RINT, calCount);
    }

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    CopyOutTile(yLocal, progress * ubLength_, currentNum);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::Process()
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

} // namespace NsGelu
#endif // GELU_H

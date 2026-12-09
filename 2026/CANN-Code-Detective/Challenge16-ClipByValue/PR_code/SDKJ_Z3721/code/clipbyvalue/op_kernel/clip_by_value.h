/*!
 * \file clip_by_value.h
 * \brief ClipByValue 算子 kernel 类定义
 *
 * 语义（与 samples/reference.py 一致，三输入同形状、逐元素）：
 *   y = max(min(x, clip_value_max), clip_value_min)
 * 实现要点：
 *   1. clip_value_min / clip_value_max 是与 x 同形状的 Tensor 输入，不是标量属性；
 *   2. 参考实现用 float64 中间计算后转回输入 dtype。由于 float64 中间结果恒等于三个
 *      操作数之一，转回输入 dtype 无舍入，因此：
 *        - fp32：直接在 fp32 上 Min/Max；
 *        - fp16：先 Cast(CAST_NONE) 到 fp32，在 fp32 上 Min/Max，再 Cast(CAST_RINT)
 *          回 fp16。这与参考实现的 float64 中间计算语义一致（结果必为原 fp16 操作数）。
 *   3. 符号零 tie-break 与 numpy 对齐（numpy 的 minimum/maximum 在相等时取第二个参数）：
 *        Min(dst, max, x)  -> 相等时返回 max（即 numpy min(x, max) 的结果）
 *        Max(dst, t,   min)-> 相等时返回 min（即 numpy max(t, min) 的结果）
 *   4. NaN：Min/Max 指令按“严格大于”比较，相等/NaN 时取固定操作数，单独依赖指令无法
 *      保证“任一输入 NaN 则输出 NaN”。这里用 Compare(EQ, src, src) 生成“非 NaN”掩码，
 *      再把掩码为 0（NaN）的位置用 Select 置为 NaN；三步覆盖 x / clip_value_min /
 *      clip_value_max 三个输入。
 *   5. Compare/Select 的 count 模式要求 count*sizeof(float) 按 256B 对齐，故计算统一
 *      使用 256B 对齐后的 cmpCount（尾部多余元素不写回 GM）。
 */

#ifndef CLIPBYVALUE_H
#define CLIPBYVALUE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clip_by_value_tiling_data.h"
#include "clip_by_value_tiling_key.h"

namespace NsClipByValue {

using namespace AscendC;

constexpr int64_t UB_ALIGN_BYTES = 32;           // UB / GM 对齐粒度（字节）
constexpr int64_t CMP_ALIGN_BYTES = 256;         // Compare/Select count 的字节对齐粒度
constexpr int64_t UB_SIZE_BYTES = 192 * 1024;    // Ascend910B 单核 UB 容量（字节）
constexpr int64_t UB_RESERVED_BYTES = 4096;      // 预留余量
constexpr int32_t BUFFER_NUM = 1;                // 每个队列 block 数（单缓冲满足正确性）

// fp16 走 fp32 中间计算：额外需要 4 个 fp32 缓冲
constexpr int64_t FP32_BUFFER_NUM = 4;

__aicore__ inline int64_t AlignUpBytes(int64_t bytes)
{
    return ((bytes + UB_ALIGN_BYTES - 1) / UB_ALIGN_BYTES) * UB_ALIGN_BYTES;
}

__aicore__ inline int64_t AlignUpElems(int64_t elems, int64_t elemPerBlock)
{
    return ((elems + elemPerBlock - 1) / elemPerBlock) * elemPerBlock;
}

template <typename T>
struct IsHalf {
    static constexpr bool value = AscendC::Std::is_same<T, half>::value;
};

template <typename T>
__aicore__ inline constexpr int64_t ElemPerBlock()
{
    return UB_ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
}

// Compare/Select 在 fp32 上做，count 按 256B（64 个 fp32）对齐
__aicore__ inline constexpr int64_t CmpAlignElems()
{
    return CMP_ALIGN_BYTES / 4;
}

// 单元素 UB 预算：4 个 dtype 缓冲（x/min/max/y）+（fp16 额外 4 个 fp32 缓冲）+ 1B 掩码
template <typename T>
__aicore__ inline constexpr int64_t BytesPerElem()
{
    return IsHalf<T>::value ? (4 * static_cast<int64_t>(sizeof(T)) + FP32_BUFFER_NUM * 4 + 1)
                            : (4 * static_cast<int64_t>(sizeof(T)) + 1);
}

template <typename T>
class ClipByValue {
public:
    __aicore__ inline ClipByValue(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y,
                                const ClipByValueTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void ComputeFloat(const LocalTensor<float>& yLocal, const LocalTensor<float>& xLocal,
                                        const LocalTensor<float>& minLocal, const LocalTensor<float>& maxLocal,
                                        uint32_t cmpCount);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueMin;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueMax;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> maskBuf;        // Compare 掩码（每元素 1 字节，fp32 语义）
    TBuf<TPosition::VECCALC> fp32BufX;       // 仅 fp16 实例化使用
    TBuf<TPosition::VECCALC> fp32BufMin;     // 仅 fp16 实例化使用
    TBuf<TPosition::VECCALC> fp32BufMax;     // 仅 fp16 实例化使用
    TBuf<TPosition::VECCALC> fp32BufY;       // 仅 fp16 实例化使用

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMMin;
    GlobalTensor<T> inputGMMax;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;   // 本核负责的元素数
    int64_t ubLength_ = 0;      // 单次 UB 循环处理的元素数（由 tiling ubFactor 得到，含兜底裁剪）
    int64_t gmOffset_ = 0;      // 本核在 GM 上的起始元素偏移
};

template <typename T>
__aicore__ inline void ClipByValue<T>::Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y,
                                            const ClipByValueTilingData* tilingData)
{
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    inputGMMin.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(clip_value_min));
    inputGMMax.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(clip_value_max));
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));

    const int64_t elemPerBlock = ElemPerBlock<T>();
    const int64_t cmpAlignElems = CmpAlignElems();

    // 空张量时 host 下发 1 个 block 的空任务（ubFactor=0）；给最小合法缓冲，
    // 保证所有 TQue/TBuf 均被 InitBuffer，随后 Process 直接返回。
    int64_t ubLength = tilingData->ubFactor;
    if (ubLength <= 0) {
        ubLength = elemPerBlock;
    }
    // UB 容量兜底：host tiling 已按平台 UB 预算给出 ubFactor；这里再裁剪一次，
    // 保证 InitBuffer 不超过 UB 容量（多次循环不改变结果）。
    int64_t maxUbElems = (UB_SIZE_BYTES - UB_RESERVED_BYTES) / BytesPerElem<T>();
    maxUbElems = (maxUbElems / elemPerBlock) * elemPerBlock;
    if (maxUbElems <= 0) {
        maxUbElems = elemPerBlock;
    }
    if (ubLength > maxUbElems) {
        ubLength = maxUbElems;
    }
    ubLength_ = ubLength;

    // dtype 队列缓冲：额外留出一个 256B 对齐块的余量
    const int64_t tensorAllocElems = ubLength_ + cmpAlignElems;
    int64_t tileBytes = AlignUpBytes(tensorAllocElems * static_cast<int64_t>(sizeof(T)));
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, tileBytes);
    pipe.InitBuffer(inputQueueMin, BUFFER_NUM, tileBytes);
    pipe.InitBuffer(inputQueueMax, BUFFER_NUM, tileBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, tileBytes);
    pipe.InitBuffer(maskBuf, AlignUpBytes(tensorAllocElems));

    if constexpr (IsHalf<T>::value) {
        const int64_t floatAllocBytes = AlignUpBytes(tensorAllocElems * static_cast<int64_t>(sizeof(float)));
        pipe.InitBuffer(fp32BufX, floatAllocBytes);
        pipe.InitBuffer(fp32BufMin, floatAllocBytes);
        pipe.InitBuffer(fp32BufMax, floatAllocBytes);
        pipe.InitBuffer(fp32BufY, floatAllocBytes);
    }

    int64_t blockFactor = tilingData->blockFactor;
    int64_t totalNum = tilingData->totalNum;
    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    gmOffset_ = blockIdx * blockFactor;

    int64_t remain = totalNum - gmOffset_;
    if (remain < 0) {
        remain = 0;
    }
    blockLength_ = (remain > blockFactor) ? blockFactor : remain;
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    int64_t gmStart = gmOffset_ + progress * ubLength_;
    // 尾块 0 填充到 32B 粒度（DataCopyPad 的 rightPadding 上限为 32 字节）
    int64_t alignNum = AlignUpElems(currentNum, ElemPerBlock<T>());
    uint8_t rightPadding = static_cast<uint8_t>(alignNum - currentNum);

    DataCopyExtParams copyParams(1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0);
    DataCopyPadExtParams<T> padParams(true, 0, rightPadding, static_cast<T>(0));

    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> minLocal = inputQueueMin.AllocTensor<T>();
    LocalTensor<T> maxLocal = inputQueueMax.AllocTensor<T>();

    DataCopyPad(xLocal, inputGMX[gmStart], copyParams, padParams);
    DataCopyPad(minLocal, inputGMMin[gmStart], copyParams, padParams);
    DataCopyPad(maxLocal, inputGMMax[gmStart], copyParams, padParams);

    inputQueueX.EnQue(xLocal);
    inputQueueMin.EnQue(minLocal);
    inputQueueMax.EnQue(maxLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::ComputeFloat(const LocalTensor<float>& yLocal, const LocalTensor<float>& xLocal,
                                                    const LocalTensor<float>& minLocal, const LocalTensor<float>& maxLocal,
                                                    uint32_t cmpCount)
{
    // y = max(min(x, clip_value_max), clip_value_min)
    // Min 交换操作数、Max 保持顺序：相等（含符号零）时与 numpy minimum/maximum 取同一操作数
    Min(yLocal, maxLocal, xLocal, static_cast<int32_t>(cmpCount));
    Max(yLocal, yLocal, minLocal, static_cast<int32_t>(cmpCount));

    // NaN 恢复：Compare(EQ) 掩码为 1 表示该元素非 NaN，掩码为 0（NaN）的位置置 NaN
#if defined(DIAG_NO_NAN)
    // DIAG: 关闭 NaN 修正，隔离问题
#else
    LocalTensor<uint8_t> maskLocal = maskBuf.Get<uint8_t>();
    const float nanValue = NumericLimits<float>::QuietNaN();

    Compare(maskLocal, xLocal, xLocal, CMPMODE::EQ, cmpCount);
    Select(yLocal, maskLocal, yLocal, nanValue, SELMODE::VSEL_TENSOR_SCALAR_MODE, cmpCount);

    Compare(maskLocal, maxLocal, maxLocal, CMPMODE::EQ, cmpCount);
    Select(yLocal, maskLocal, yLocal, nanValue, SELMODE::VSEL_TENSOR_SCALAR_MODE, cmpCount);

    Compare(maskLocal, minLocal, minLocal, CMPMODE::EQ, cmpCount);
    Select(yLocal, maskLocal, yLocal, nanValue, SELMODE::VSEL_TENSOR_SCALAR_MODE, cmpCount);
#endif
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> minLocal = inputQueueMin.DeQue<T>();
    LocalTensor<T> maxLocal = inputQueueMax.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    // Compare/Select 的 256B 对齐粒度（fp32 语义）
    const uint32_t cmpCount = static_cast<uint32_t>(AlignUpElems(currentNum, CmpAlignElems()));

    if constexpr (IsHalf<T>::value) {
        LocalTensor<float> fx = fp32BufX.Get<float>();
        LocalTensor<float> fmn = fp32BufMin.Get<float>();
        LocalTensor<float> fmx = fp32BufMax.Get<float>();
        LocalTensor<float> fy = fp32BufY.Get<float>();

        // fp16 -> fp32（CAST_NONE 精确转换，inf/NaN 保持）
        Cast(fx, xLocal, RoundMode::CAST_NONE, cmpCount);
        Cast(fmn, minLocal, RoundMode::CAST_NONE, cmpCount);
        Cast(fmx, maxLocal, RoundMode::CAST_NONE, cmpCount);

        ComputeFloat(fy, fx, fmn, fmx, cmpCount);

        // fp32 -> fp16（CAST_RINT 舍入；结果必为原 fp16 操作数之一，故无舍入误差）
        Cast(yLocal, fy, RoundMode::CAST_RINT, cmpCount);
    } else {
        ComputeFloat(yLocal, xLocal, minLocal, maxLocal, cmpCount);
    }

    outputQueueY.EnQue<T>(yLocal);

    inputQueueX.FreeTensor(xLocal);
    inputQueueMin.FreeTensor(minLocal);
    inputQueueMax.FreeTensor(maxLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    int64_t gmStart = gmOffset_ + progress * ubLength_;

    // 只写 currentNum 个元素（尾块不越界写 GM）
    DataCopyExtParams copyParams(1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0);
    DataCopyPad(outputGMY[gmStart], yLocal, copyParams);

    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;   // 空张量 / 空核：空任务直接返回
    }

    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; ++i) {
        int64_t currentNum = blockLength_ - i * ubLength_;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsClipByValue
#endif // CLIPBYVALUE_H

/*!
 * \file addcmul.h
 * \brief Addcmul 算子 kernel 类定义
 *
 * 计算公式：y = input + value * x1 * x2
 * 三输入算子：三条 VECIN 队列各自 CopyIn，三路 GM 按核切分，
 * kernel 内用 Mul / Duplicate / Mul / Add 复合计算。
 */

#ifndef ADDCMUL_H
#define ADDCMUL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"

namespace NsAddcmul {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;        // 队列双缓冲深度
constexpr int64_t MAX_TILE = 4096;       // 单次 UB 分块上限，避免 4*2+2 块缓冲区撑爆 UB
constexpr int64_t ALIGN_BYTES = 32;      // MTE 搬运地址/长度对齐字节数

template <typename T>
class Addcmul {
public:
    __aicore__ inline Addcmul() {}

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                const AddcmulTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t curNum);
    __aicore__ inline void Compute(int64_t curNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t curNum);
    __aicore__ inline bool GmAligned(int64_t offset, int64_t num) const;

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueInput; // 输入 input
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueX1;    // 输入 x1
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueX2;    // 输入 x2
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueY;   // 输出 y
    TBuf<TPosition::VECCALC> prodBuf;                // 临时：x1 * x2，之后复用为 value * x1 * x2
    TBuf<TPosition::VECCALC> valueBuf;               // 临时：value 广播向量

    GlobalTensor<T> gmInput;
    GlobalTensor<T> gmX1;
    GlobalTensor<T> gmX2;
    GlobalTensor<T> gmY;

    int64_t coreOffset = 0;  // 本核在全局数据中的起始元素偏移
    int64_t coreLength = 0;  // 本核负责的元素数
    int64_t tileLength = 0;  // 每次 UB 循环的元素数
    float value = 0.0f;      // 属性 value
};

template <typename T>
__aicore__ inline bool Addcmul<T>::GmAligned(int64_t offset, int64_t num) const
{
    const int64_t elemBytes = static_cast<int64_t>(sizeof(T));
    return (offset * elemBytes) % ALIGN_BYTES == 0 && (num * elemBytes) % ALIGN_BYTES == 0;
}

template <typename T>
__aicore__ inline void Addcmul<T>::Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                        const AddcmulTilingData* tilingData)
{
    value = tilingData->value;
    gmInput.SetGlobalBuffer((__gm__ T*)input);
    gmX1.SetGlobalBuffer((__gm__ T*)x1);
    gmX2.SetGlobalBuffer((__gm__ T*)x2);
    gmY.SetGlobalBuffer((__gm__ T*)y);

    // 多核切分：三路输入与输出共用同一套偏移（同形状、连续排布）
    const int64_t totalNum = tilingData->totalNum;
    const int64_t blockFactor = tilingData->blockFactor;
    coreOffset = static_cast<int64_t>(GetBlockIdx()) * blockFactor;
    if (blockFactor <= 0 || coreOffset >= totalNum) {
        coreLength = 0; // 尾核无数据
        return;
    }
    const int64_t remain = totalNum - coreOffset;
    coreLength = remain < blockFactor ? remain : blockFactor;

    int64_t rawTile = tilingData->ubFactor;
    if (rawTile <= 0) {
        rawTile = coreLength;
    }
    if (rawTile > MAX_TILE) {
        rawTile = MAX_TILE;
    }
    // 缓冲区字节数按 32B 向上对齐，保证队列内每个 buffer 的起始地址满足 MTE 对齐要求
    const int64_t alignElem = ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
    tileLength = (rawTile + alignElem - 1) / alignElem * alignElem;
    if (tileLength <= 0) {
        tileLength = alignElem;
    }

    const int64_t bufBytes = tileLength * static_cast<int64_t>(sizeof(T));
    pipe.InitBuffer(inQueInput, BUFFER_NUM, bufBytes);
    pipe.InitBuffer(inQueX1, BUFFER_NUM, bufBytes);
    pipe.InitBuffer(inQueX2, BUFFER_NUM, bufBytes);
    pipe.InitBuffer(outQueY, BUFFER_NUM, bufBytes);
    pipe.InitBuffer(prodBuf, bufBytes);
    pipe.InitBuffer(valueBuf, bufBytes);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(int64_t progress, int64_t curNum)
{
    // 三条 VECIN 队列各自 AllocTensor -> DataCopy -> EnQue
    LocalTensor<T> inputLocal = inQueInput.AllocTensor<T>();
    LocalTensor<T> x1Local = inQueX1.AllocTensor<T>();
    LocalTensor<T> x2Local = inQueX2.AllocTensor<T>();
    const int64_t offset = coreOffset + progress * tileLength;

    if (GmAligned(offset, curNum)) {
        const uint32_t count = static_cast<uint32_t>(curNum);
        DataCopy(inputLocal, gmInput[offset], count);
        DataCopy(x1Local, gmX1[offset], count);
        DataCopy(x2Local, gmX2[offset], count);
    } else {
        // 首地址或长度不满足 32B 对齐时退回 DataCopyPad
        DataCopyExtParams params;
        params.blockCount = 1;
        params.blockLen = static_cast<uint32_t>(curNum * static_cast<int64_t>(sizeof(T)));
        params.srcStride = 0;
        params.dstStride = 0;
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(inputLocal, gmInput[offset], params, padParams);
        DataCopyPad(x1Local, gmX1[offset], params, padParams);
        DataCopyPad(x2Local, gmX2[offset], params, padParams);
    }
    inQueInput.EnQue(inputLocal);
    inQueX1.EnQue(x1Local);
    inQueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Compute(int64_t curNum)
{
    LocalTensor<T> inputLocal = inQueInput.DeQue<T>();
    LocalTensor<T> x1Local = inQueX1.DeQue<T>();
    LocalTensor<T> x2Local = inQueX2.DeQue<T>();
    LocalTensor<T> yLocal = outQueY.AllocTensor<T>();
    LocalTensor<T> prodLocal = prodBuf.Get<T>();
    LocalTensor<T> valueLocal = valueBuf.Get<T>();

    const uint32_t count = static_cast<uint32_t>(curNum);
    Mul(prodLocal, x1Local, x2Local, count);                       // x1 * x2
    Duplicate(valueLocal, static_cast<T>(value), count);           // value 广播成向量
    Mul(prodLocal, prodLocal, valueLocal, count);                  // value * x1 * x2
    Add(yLocal, inputLocal, prodLocal, count);                     // input + value * x1 * x2

    outQueY.EnQue<T>(yLocal);
    inQueInput.FreeTensor(inputLocal);
    inQueX1.FreeTensor(x1Local);
    inQueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(int64_t progress, int64_t curNum)
{
    LocalTensor<T> yLocal = outQueY.DeQue<T>();
    const int64_t offset = coreOffset + progress * tileLength;
    if (GmAligned(offset, curNum)) {
        DataCopy(gmY[offset], yLocal, static_cast<uint32_t>(curNum));
    } else {
        DataCopyExtParams params;
        params.blockCount = 1;
        params.blockLen = static_cast<uint32_t>(curNum * static_cast<int64_t>(sizeof(T)));
        params.srcStride = 0;
        params.dstStride = 0;
        DataCopyPad(gmY[offset], yLocal, params);
    }
    outQueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
{
    if (coreLength <= 0 || tileLength <= 0) {
        return;
    }
    const int64_t loopCount = (coreLength + tileLength - 1) / tileLength;
    for (int64_t i = 0; i < loopCount; ++i) {
        const int64_t remain = coreLength - i * tileLength;
        const int64_t curNum = remain < tileLength ? remain : tileLength;
        CopyIn(i, curNum);
        Compute(curNum);
        CopyOut(i, curNum);
    }
}

} // namespace NsAddcmul
#endif // ADDCMUL_H

/*!
 * \file less_equal.h
 * \brief LessEqual 算子 kernel 实现：y = (x1 <= x2)，逐元素比较，输出 bool
 */

#ifndef LESSEQUAL_H
#define LESSEQUAL_H

#include <type_traits>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"

namespace NsLessEqual {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
// 向量指令按 256 字节为一个 repeat 处理数据，Compare / Select / Cast 的 count 按 256 个元素对齐
// （float 为 1024 字节、half 为 512 字节、uint8_t 为 256 字节，均为 256 字节的整数倍）
constexpr int64_t CMP_ALIGN_ELEMS = 256;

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
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    TBuf<TPosition::VECCALC> maskBuf_;  // Compare 结果，每个元素 1 bit
    TBuf<TPosition::VECCALC> selBuf_;   // Select 结果，每个元素为 1 / 0（类型 T）
    TBuf<TPosition::VECCALC> oneBuf_;   // 常量 1（类型 T）
    TBuf<TPosition::VECCALC> halfBuf_;  // 仅 float 使用：float -> half -> uint8_t 两段 Cast 的中间结果

    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<uint8_t> outputGMY;  // bool 在内存中占 1 字节

    int64_t blockOffset_ = 0;  // 本 core 起始元素下标
    int64_t blockLength_ = 0;  // 本 core 负责的元素个数
    int64_t ubLength_ = 0;     // 单次 tiling 搬入的元素个数（256 的整数倍）
};
/*
 * 约定（与 op_host/less_equal_tiling.cpp 一致）：
 *   第 blockIdx 个 core 负责 [blockIdx * blockFactor, blockIdx * blockFactor + blockFactor)，
 *   最后一个 core 只处理剩余部分；blockFactor 与 ubFactor 均为 256 的整数倍。
 */
template <typename T>
__aicore__ inline void LessEqual<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
{
    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    blockOffset_ = blockIdx * tilingData->blockFactor;
    blockLength_ = tilingData->totalNum - blockOffset_;
    if (blockLength_ > tilingData->blockFactor) {
        blockLength_ = tilingData->blockFactor;
    }
    // 本 core 没有数据，不申请 UB
    if (blockLength_ <= 0) {
        return;
    }

    ubLength_ = tilingData->ubFactor;
    if (ubLength_ > blockLength_) {
        // 向上取到 256 个元素对齐，保证向量指令的 count 不越过 UB 缓冲区
        ubLength_ = (blockLength_ + CMP_ALIGN_ELEMS - 1) / CMP_ALIGN_ELEMS * CMP_ALIGN_ELEMS;
    }

    inputGMX1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1));
    inputGMX2.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2));
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y));

    int64_t ubBytes = ubLength_ * static_cast<int64_t>(sizeof(T));
    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, ubBytes);
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, ubBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * static_cast<int64_t>(sizeof(uint8_t)));
    pipe.InitBuffer(maskBuf_, ubLength_ / 8);  // 每个元素 1 bit
    pipe.InitBuffer(selBuf_, ubBytes);
    pipe.InitBuffer(oneBuf_, ubBytes);
    if constexpr (std::is_same<T, float>::value) {
        pipe.InitBuffer(halfBuf_, ubLength_ * 2);
    }

    // 常量 1 只需初始化一次，后续每个 tiling 复用
    LocalTensor<T> oneLocal = oneBuf_.Get<T>();
    Duplicate(oneLocal, static_cast<T>(1), static_cast<int32_t>(ubLength_));
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();
    DataCopy(x1Local, inputGMX1[blockOffset_ + progress], currentNum);
    DataCopy(x2Local, inputGMX2[blockOffset_ + progress], currentNum);
    inputQueueX1.EnQue(x1Local);
    inputQueueX2.EnQue(x2Local);
}

/*
 * x1 <= x2 的结果按下面三步得到 bool（每个元素 1 字节，0 / 1）：
 *   1. Compare：按位比较，结果每个元素 1 bit
 *   2. Select：bit 为 1 取常量 1，bit 为 0 取常量 0，得到类型 T 的 1 / 0
 *   3. Cast：转成 uint8_t；float 不能直接转 uint8_t，先转 half（1.0 / 0.0 精确可表示）再转 uint8_t
 * currentNum 不是 256 个元素的整数倍时，向量指令的 count 向上取整，多算的部分不搬出。
 */
template <typename T>
__aicore__ inline void LessEqual<T>::Compute(int64_t currentNum)
{
    int64_t calcNum = (currentNum + CMP_ALIGN_ELEMS - 1) / CMP_ALIGN_ELEMS * CMP_ALIGN_ELEMS;
    if (calcNum > ubLength_) {
        calcNum = ubLength_;
    }
    uint32_t count = static_cast<uint32_t>(calcNum);

    LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
    LocalTensor<uint8_t> yLocal = outputQueueY.AllocTensor<uint8_t>();

    LocalTensor<uint8_t> maskLocal = maskBuf_.Get<uint8_t>();
    LocalTensor<T> selLocal = selBuf_.Get<T>();
    LocalTensor<T> oneLocal = oneBuf_.Get<T>();

    Compare(maskLocal, x1Local, x2Local, CMPMODE::LE, count);
    Select(selLocal, maskLocal, oneLocal, static_cast<T>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
    if constexpr (std::is_same<T, float>::value) {
        LocalTensor<half> halfLocal = halfBuf_.Get<half>();
        Cast(halfLocal, selLocal, RoundMode::CAST_NONE, count);
        Cast(yLocal, halfLocal, RoundMode::CAST_NONE, count);
    } else {
        Cast(yLocal, selLocal, RoundMode::CAST_NONE, count);
    }

    outputQueueY.EnQue<uint8_t>(yLocal);
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<uint8_t> yLocal = outputQueueY.DeQue<uint8_t>();
    DataCopy(outputGMY[blockOffset_ + progress], yLocal, currentNum);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; ++i) {
        int64_t progress = i * ubLength_;
        int64_t currentNum = blockLength_ - progress;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
    }
}

} // namespace NsLessEqual
#endif // LESSEQUAL_H

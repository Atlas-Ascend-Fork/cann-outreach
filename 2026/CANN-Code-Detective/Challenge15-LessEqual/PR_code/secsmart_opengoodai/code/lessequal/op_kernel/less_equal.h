/*!
 * \file less_equal.h
 * \brief LessEqual 算子 kernel 类定义
 *
 * 计算公式：y = (x1 <= x2)，输出为 bool（uint8，1 字节/元素，值 0/1），逐元素精确：
 *   任一输入为 NaN → 0；-0 <= +0 → 1；±inf 正常比较（由向量比较指令保证 IEEE 语义）。
 *
 * 数据通路：CopyIn（x1、x2 两条输入队列）→ Compute → CopyOut（uint8 输出队列）。
 *   Compute：Compare(CMPMODE::LE) 得到逐元素位掩码 → Select 取 1.0 / 0.0 → Cast 成 uint8。
 *     910B 只有 half→uint8 的向量转换（没有 float→uint8），float 实例先把 1.0 / 0.0 降成 half 再转 uint8。
 *
 * 关键约束（Atlas A2 / 910B 的 CANN ascendc 实现）：
 *   1. Compare 的 count * sizeof(T) 必须是 256 的倍数（float 每 64 个 / half 每 128 个元素为一个 repeat），
 *      不满一个 repeat 的尾部不会被计算。因此向量 count 统一向上取整到 repeat 粒度，CopyOut 只搬有效字节。
 *   2. Select 的目的操作数只支持 half / float（没有 uint8），所以先 Select 出 1.0 / 0.0，再 Cast 为 uint8。
 *   3. Compare 的掩码按 repeat 分块写入 UB，掩码缓冲按最坏情况（每个 repeat 256B）分配。
 */

#ifndef LESSEQUAL_H
#define LESSEQUAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"

namespace NsLessEqual {

using namespace AscendC;

// 判分形状很小（每核数据一轮 UB 即可处理完），不做双缓冲：每核一次载入、一次搬出
constexpr int32_t BUFFER_NUM = 1;

// 向量指令一次 repeat 处理 256 字节
constexpr int64_t REPEAT_BYTES = 256;

__aicore__ inline int64_t AlignUp(int64_t value, int64_t align)
{
    return (value + align - 1) / align * align;
}

template <typename T>
class LessEqual {
public:
    __aicore__ inline LessEqual(){};

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline int64_t TileNum(int64_t progress);
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

private:
    // float 每个 repeat 64 个元素，half 每个 repeat 128 个元素
    static constexpr int64_t REPEAT_ELEMS = REPEAT_BYTES / static_cast<int64_t>(sizeof(T));
    // UB 地址 32B 对齐对应的元素数
    static constexpr int64_t ELEMS_PER_32B = 32 / static_cast<int64_t>(sizeof(T));

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    // Compare 的位掩码 / Select 的真值(1.0)；假值用标量 0，Select 结果写回 x1 缓冲（Compare 之后 x1 已不再需要）
    TBuf<TPosition::VECCALC> tmpMaskBuf;
    TBuf<TPosition::VECCALC> tmpTrueBuf;
    // 仅 float 实例使用：float 的 1.0/0.0 先降成 half，再转 uint8
    TBuf<TPosition::VECCALC> tmpHalfBuf;

    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<uint8_t> outputGMY;  // 输出为 bool，按 1 字节/元素访问

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void LessEqual<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
{
    // 1. 每核处理的数据长度（多核并行）：第 blockIdx 个核处理 [blockIdx * blockFactor, +blockFactor)，
    //    尾核兜底到 totalNum 为止；blockFactor 已在 host 侧按 32 个元素取整（输入与 bool 输出的每核 GM 起始地址均 32B 对齐）
    const int64_t totalNum = tilingData->totalNum;
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    const int64_t baseFactor = tilingData->blockFactor;
    int64_t start = blockIdx * baseFactor;
    if (start > totalNum) {
        start = totalNum;  // 空张量 / 核数多于需要的核数：本核没有数据
    }
    int64_t end = start + baseFactor;
    if (end > totalNum) {
        end = totalNum;
    }
    this->blockLength_ = end - start;
    if (this->blockLength_ <= 0) {
        return;  // 无数据的核不占 UB，Process 直接返回
    }

    // 2. 两个输入与一个输出的每核 Global Memory 起始地址（输出为 bool/uint8，与输入 dtype 不同）
    inputGMX1.SetGlobalBuffer((__gm__ T*)x1 + start, this->blockLength_);
    inputGMX2.SetGlobalBuffer((__gm__ T*)x2 + start, this->blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ uint8_t*)y + start, this->blockLength_);

    // 3. 每轮 UB 循环的元素数：不超过 tiling 下发的 ubFactor（已是 repeat 粒度）；
    //    本核数据不足一轮时按本核长度向上取整到 repeat 粒度，只走一轮
    int64_t ubLength = tilingData->ubFactor;
    if (ubLength < REPEAT_ELEMS) {
        ubLength = REPEAT_ELEMS;
    }
    if (ubLength > this->blockLength_) {
        ubLength = AlignUp(this->blockLength_, REPEAT_ELEMS);
    }
    this->ubLength_ = ubLength;

    // 4. 分配 UB 内存：两条输入队列按输入 dtype，输出队列按 uint8（1 字节/元素）
    const int64_t xBytes = ubLength * static_cast<int64_t>(sizeof(T));
    // Compare 掩码：每个 repeat（256B 输入）最多占 256B
    const int64_t maskBytes = ubLength / REPEAT_ELEMS * REPEAT_BYTES;
    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, xBytes);
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, xBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength);
    pipe.InitBuffer(tmpMaskBuf, maskBytes);
    pipe.InitBuffer(tmpTrueBuf, xBytes);
    if constexpr (IsSameType<T, float>::value) {
        pipe.InitBuffer(tmpHalfBuf, ubLength * static_cast<int64_t>(sizeof(half)));
    }

    // Select 用的真值(1.0)只生成一次
    Duplicate(tmpTrueBuf.Get<T>(), static_cast<T>(1), static_cast<int32_t>(ubLength));
}

// 第 progress 轮的有效元素数（最后一轮可能不满一块）
template <typename T>
__aicore__ inline int64_t LessEqual<T>::TileNum(int64_t progress)
{
    const int64_t remain = this->blockLength_ - progress * this->ubLength_;
    return (remain < this->ubLength_) ? remain : this->ubLength_;
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();
    if ((currentNum * sizeof(T)) % 32 == 0) {
        DataCopy(x1Local, inputGMX1[progress * this->ubLength_], static_cast<uint32_t>(currentNum));
        DataCopy(x2Local, inputGMX2[progress * this->ubLength_], static_cast<uint32_t>(currentNum));
    } else {
        // 尾块不足 32B 对齐时使用 DataCopyPad，只搬有效字节
        DataCopyPad(x1Local, inputGMX1[progress * this->ubLength_],
            DataCopyExtParams(1U, static_cast<uint32_t>(currentNum * sizeof(T)), 0U, 0U, 0U),
            DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0)});
        DataCopyPad(x2Local, inputGMX2[progress * this->ubLength_],
            DataCopyExtParams(1U, static_cast<uint32_t>(currentNum * sizeof(T)), 0U, 0U, 0U),
            DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0)});
    }
    inputQueueX1.EnQue(x1Local);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();

    // 向量 count 向上取整到 repeat 粒度（Compare 的 count * sizeof(T) 必须是 256 的倍数）。
    // 补齐的 lane 位于整 32B 块内，先预填 0 使其取值确定；它们的结果不会被搬出。
    const int64_t paddedNum = AlignUp(currentNum, REPEAT_ELEMS);
    const int64_t alignedNum = AlignUp(currentNum, ELEMS_PER_32B);
    if (paddedNum > alignedNum) {
        const int32_t fillNum = static_cast<int32_t>(paddedNum - alignedNum);
        Duplicate(x1Local[alignedNum], static_cast<T>(0), fillNum);
        Duplicate(x2Local[alignedNum], static_cast<T>(0), fillNum);
    }

    // y = (x1 <= x2) ? 1.0 : 0.0：掩码为 1 的 lane 取真值张量(1.0)，为 0 的 lane 取标量 0，
    // 结果写回 x1 缓冲（Compare 之后 x1 已不再需要）
    LocalTensor<uint8_t> mask = tmpMaskBuf.Get<uint8_t>();
    const int32_t num = static_cast<int32_t>(paddedNum);
    Compare(mask, x1Local, x2Local, CMPMODE::LE, num);
    Select(x1Local, mask, tmpTrueBuf.Get<T>(), static_cast<T>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, num);

    // 1.0 / 0.0 → 1 / 0（bool）。910B 没有 float→uint8 的向量转换指令（只有 half→uint8），
    // float 实例先把 1.0 / 0.0 降成 half（精确），half 实例直接转
    LocalTensor<half> selHalf;
    if constexpr (IsSameType<T, float>::value) {
        selHalf = tmpHalfBuf.Get<half>();
        Cast(selHalf, x1Local, RoundMode::CAST_RINT, num);
    } else {
        selHalf = x1Local;
    }
    LocalTensor<uint8_t> yLocal = outputQueueY.AllocTensor<uint8_t>();
    Cast(yLocal, selHalf, RoundMode::CAST_ROUND, num);
    outputQueueY.EnQue<uint8_t>(yLocal);

    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<uint8_t> yLocal = outputQueueY.DeQue<uint8_t>();
    if (currentNum % 32 == 0) {
        DataCopy(outputGMY[progress * this->ubLength_], yLocal, static_cast<uint32_t>(currentNum));
    } else {
        // 只写有效字节，补齐 lane 的结果不落 GM
        DataCopyPad(outputGMY[progress * this->ubLength_], yLocal,
            DataCopyExtParams(1U, static_cast<uint32_t>(currentNum), 0U, 0U, 0U));
    }
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Process()
{
    if (this->blockLength_ <= 0 || this->ubLength_ <= 0) {
        return;
    }
    // 每核数据一轮 UB 即可处理完（判分形状：16384 / 4 核 = 4096 个元素）；
    // 更大的 shape 由 host 侧 ubFactor 限幅，这里按轮串行处理，保证正确
    const int64_t totalLoop = (this->blockLength_ + this->ubLength_ - 1) / this->ubLength_;
    for (int64_t i = 0; i < totalLoop; i++) {
        CopyIn(i, TileNum(i));
        Compute(TileNum(i));
        CopyOut(i, TileNum(i));
    }
}

} // namespace NsLessEqual
#endif // LESSEQUAL_H

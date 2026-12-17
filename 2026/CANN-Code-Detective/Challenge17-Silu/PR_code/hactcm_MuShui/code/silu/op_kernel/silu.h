/*!
 * \file silu.h
 * \brief Silu 算子 kernel 类定义
 *
 * 计算公式：y = x * sigmoid(x) = x * (1 / (1 + exp(-x)))
 * Muls/Exp/Adds 组合求分母，Div 做除法（内部含牛顿迭代精化，精度达标；
 * 不用 Reciprocal —— vrec 指令仅 ~2^-8 精度，无法通过验证集）
 * 性能：tileLength 按本核实际长度 blockLength_ 对齐（单 tile 化，loop=1），
 * 每核仅一次 GM 往返；尾核/尾块用 currentNum 收口，不越界。
 * 契约：tilingData->tileNum 由 host 侧下发（固定 8），本实现采用单 tile 化后
 * kernel 不再按 tileNum 分块（tileLength 直接取本核全长），该字段保留是为了
 * 与初始模板的 tiling 数据布局兼容（UT 直接构造 totalLength/tileNum 两字段）。
 */

#ifndef SILU_H
#define SILU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "silu_tiling_data.h"
#include "silu_tiling_key.h"

namespace NsSilu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2; // 双缓冲：每队列 2 块 UB

template <typename DT_X>
class Silu {
public:
    __aicore__ inline Silu() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<DT_X> inputGMX;
    GlobalTensor<DT_X> outputGMY;

    int64_t blockLength_ = 0; // 本核处理的元素数（尾核取剩余部分）
    int64_t tileLength_ = 0;  // UB 单次循环处理的元素数
};

template <typename DT_X>
__aicore__ inline void Silu<DT_X>::Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData)
{
    // 本核处理的数据长度：totalLength 减去前面核已分配长度后与每核上限取小，
    // 保证尾核不越界（host 侧 blockFactor = ceil(totalLength / coreNum) 均分下发）
    // kernel 侧无 CeilDiv（host 工具），用原生算术：(a + b - 1) / b
    int64_t blockFactor =
        (static_cast<int64_t>(tilingData->totalLength) + AscendC::GetBlockNum() - 1) / AscendC::GetBlockNum();
    int64_t remainderLength =
        static_cast<int64_t>(tilingData->totalLength) - blockFactor * AscendC::GetBlockIdx();
    this->blockLength_ = (remainderLength > blockFactor) ? blockFactor : remainderLength;

    // UB 单次循环处理的元素数：直接按本核实际长度 blockLength_ 向上对齐到 32 字节
    // （float 8 元素 / half 16 元素），使 loopCount = 1（单 tile 完成本核全部数据，
    // 仅一次 GM 往返）。
    // 下限取 alignElems（而非 1）：blockLength_ 小于 alignElems 时对齐结果仍为 alignElems，
    // 保证 InitBuffer 的 bufferSize 是 32 字节整数倍、且 Compute 的 calcCount（对齐后）
    // 恒不超过已分配 buffer 长度，小 shape 不会触发断言或 UB 越界。
    // 上限 4096 元素（16KB/块，2 队列 × 双缓冲 = 64KB < 910B 192KB UB）：
    // 超大 shape 自动回退多块循环，仍由 Process 的 currentNum 收口不越界。
    int64_t alignElems = 32 / static_cast<int64_t>(sizeof(DT_X));
    int64_t alignedLen = ((this->blockLength_ + alignElems - 1) / alignElems) * alignElems;
    constexpr int64_t MAX_TILE_ELEMS = 4096;
    this->tileLength_ = (alignedLen < MAX_TILE_ELEMS) ? alignedLen : MAX_TILE_ELEMS;
    if (this->tileLength_ < alignElems) {
        this->tileLength_ = alignElems;
    }

    // 设置每个核的 Global Memory 起始地址（关键的多核切分逻辑）
    inputGMX.SetGlobalBuffer((__gm__ DT_X*)x + blockFactor * AscendC::GetBlockIdx(), this->blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ DT_X*)y + blockFactor * AscendC::GetBlockIdx(), this->blockLength_);

    // 为输入队列与输出队列分配 UB 内存
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, this->tileLength_ * sizeof(DT_X));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, this->tileLength_ * sizeof(DT_X));
}

template <typename DT_X>
__aicore__ inline void Silu<DT_X>::Process()
{
    // 单 tile：tileLength_ 已按 blockLength_ 对齐，loopCount 通常为 1；
    // 超大 shape 回退多块时，最后一块用剩余元素数 currentNum，避免尾块越界
    // kernel 侧无 CeilDiv（host 工具），用原生算术：(a + b - 1) / b
    int64_t loopCount = (this->blockLength_ + this->tileLength_ - 1) / this->tileLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum =
            (i == (loopCount - 1)) ? (this->blockLength_ - this->tileLength_ * i) : this->tileLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

template <typename DT_X>
__aicore__ inline void Silu<DT_X>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<DT_X> xLocal = inputQueueX.AllocTensor<DT_X>();
    // currentNum 为尾块实际元素数，DataCopyPad 可搬任意长度，避免尾块越界。
    // blockLen 为 16 位字段（上限 65535 字节）：tileLength_ 已被 Init 的
    // MAX_TILE_ELEMS(4096) 封顶，最大字节数 4096×4=16384 小于 65535，不会截断；
    // 尾块 currentNum 小于等于 tileLength_，同样安全。
    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(DT_X);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPad(xLocal, inputGMX[progress * this->tileLength_], copyParams, {false, 0, 0, 0});
    inputQueueX.EnQue(xLocal);
}

template <typename DT_X>
__aicore__ inline void Silu<DT_X>::Compute(int64_t currentNum)
{
    LocalTensor<DT_X> xLocal = inputQueueX.DeQue<DT_X>();
    LocalTensor<DT_X> yLocal = outputQueueY.AllocTensor<DT_X>();
    LocalTensor<DT_X> oneLocal = outputQueueY.AllocTensor<DT_X>();
    // 矢量指令要求计算长度按 32 字节对齐（float 为 8 个元素、half 为 16 个），
    // 不足时向上对齐计算，多余部分仍在 buffer 范围内，CopyOut 只回拷有效部分
    int64_t alignElems = 32 / static_cast<int64_t>(sizeof(DT_X));
    int64_t calcCount = ((currentNum + alignElems - 1) / alignElems) * alignElems;
    // 标量用 DT_X(...) 构造：half 实例得 half 标量，float 实例得 float 标量
    Muls(yLocal, xLocal, DT_X(-1), calcCount);       // yLocal = -x
    Exp(yLocal, yLocal, calcCount);                 // yLocal = exp(-x)
    Adds(yLocal, yLocal, DT_X(1), calcCount);        // yLocal = 1 + exp(-x)
    Duplicate(oneLocal, DT_X(1), calcCount);       // oneLocal = 1（独立 Tensor，不覆写 yLocal）
    Div(yLocal, oneLocal, yLocal, calcCount);       // yLocal = 1 / (1 + exp(-x)) = sigmoid(x)
    Mul(yLocal, xLocal, yLocal, calcCount);         // yLocal = x * sigmoid(x)
    outputQueueY.EnQue<DT_X>(yLocal);
    inputQueueX.FreeTensor(xLocal);
    outputQueueY.FreeTensor(oneLocal);
}

template <typename DT_X>
__aicore__ inline void Silu<DT_X>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<DT_X> yLocal = outputQueueY.DeQue<DT_X>();
    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(DT_X);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPad(outputGMY[progress * this->tileLength_], yLocal, copyParams);
    outputQueueY.FreeTensor(yLocal);
}

} // namespace NsSilu
#endif // SILU_H
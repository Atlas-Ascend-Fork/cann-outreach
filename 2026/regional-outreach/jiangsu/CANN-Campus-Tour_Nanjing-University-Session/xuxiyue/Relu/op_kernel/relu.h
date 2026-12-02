/*!
 * \file relu.h
 * \brief Relu 算子 Kernel 类定义（Vector 三段式流水线：CopyIn -> Compute -> CopyOut）
 *
 * 数据类型固定为 float16（__half）。
 */

#ifndef RELU_H
#define RELU_H

#include "kernel_operator.h"
#include "relu_tiling_data.h"

namespace NsRelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2; // 双缓冲

class Relu {
public:
    __aicore__ inline Relu() {}

    /*!
     * \brief 初始化 GM/UB 地址、按 blockIdx 设置每核数据偏移、分配双缓冲队列
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ReluTilingData* tilingData);

    /*!
     * \brief 主流程：按 ubFactor 逐块处理本核负责的 blockFactor 个元素
     */
    __aicore__ inline void Process();

private:
    /*!
     * \brief GM -> UB：搬运 progress 处的 currentNum 个元素
     */
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);

    /*!
     * \brief 计算：y = max(0, x)，对 currentNum 个元素执行
     */
    __aicore__ inline void Compute(int64_t currentNum);

    /*!
     * \brief UB -> GM：将 progress 处的 currentNum 个元素写回
     */
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;   // 输入队列（双缓冲）
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY; // 输出队列（双缓冲）
    GlobalTensor inputGMX;
    GlobalTensor outputGMY;

    int64_t blockLength_ = 0; // 本核处理的元素数量
    int64_t ubLength_ = 0;    // 每次 UB 处理的数据量
};

__aicore__ inline void Relu::Init(GM_ADDR x, GM_ADDR y, const ReluTilingData* tilingData)
{
    /*
     * 当前 Core 负责的数据量。
     */
    blockLength_ = tilingData->blockFactor;

    /*
     * 单次 UB 处理的数据量。
     */
    ubLength_ = tilingData->ubFactor;

    /*
     * Kernel 侧保护：确保 ubLength_ 合法。
     * Host 正常执行时 ubFactor 已按真实 UB 大小计算好，
     * 这里保证 Kernel 自身足够健壮。
     */
    if (ubLength_ <= 0 || ubLength_ > blockLength_) {
        ubLength_ = blockLength_;
    }
    if (ubLength_ <= 0) {
        ubLength_ = 1;
    }

    /*
     * 当前 Core 在 GM 中的起始位置（多核切分）。
     */
    const int64_t gmOffset = blockLength_ * static_cast<int64_t>(GetBlockIdx());
    inputGMX.SetGlobalBuffer((__gm__ __half*)x + gmOffset, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ __half*)y + gmOffset, blockLength_);

    /*
     * Input / Output 均使用 Double Buffer（InitBuffer 长度单位为 Byte）。
     */
    pipe.InitBuffer(inputQueueX, BUFFER_NUM,
        static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(__half))));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM,
        static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(__half))));
}

__aicore__ inline void Relu::CopyIn(int64_t progress, int64_t currentNum)
{
    /*
     * 从 VECIN Queue 申请 LocalTensor。
     */
    LocalTensor xLocal = inputQueueX.AllocTensor();

    /*
     * GM -> UB。
     */
    AscendC::DataCopy(xLocal, inputGMX[progress], static_cast<uint32_t>(currentNum));

    /*
     * 放入输入 Queue，等待 Compute。
     */
    inputQueueX.EnQue(xLocal);
}

__aicore__ inline void Relu::Compute(int64_t currentNum)
{
    /*
     * 获取输入 Tensor。
     */
    LocalTensor xLocal = inputQueueX.DeQue();

    /*
     * 为输出申请 Tensor。
     */
    LocalTensor yLocal = outputQueueY.AllocTensor();

    /*
     * y = max(0, x)
     *
     * 显式写 AscendC::Relu，
     * 避免和当前 NsRelu::Relu 类同名冲突。
     */
    AscendC::Relu(yLocal, xLocal, static_cast<uint32_t>(currentNum));

    /*
     * 输出进入 VECOUT Queue。
     */
    outputQueueY.EnQue(yLocal);

    /*
     * 输入 Tensor 已经使用完毕。
     */
    inputQueueX.FreeTensor(xLocal);
}

__aicore__ inline void Relu::CopyOut(int64_t progress, int64_t currentNum)
{
    /*
     * 从输出 Queue 获取计算结果。
     */
    LocalTensor yLocal = outputQueueY.DeQue();

    /*
     * UB -> GM。
     */
    AscendC::DataCopy(outputGMY[progress], yLocal, static_cast<uint32_t>(currentNum));

    /*
     * 释放输出 Tensor。
     */
    outputQueueY.FreeTensor(yLocal);
}

__aicore__ inline void Relu::Process()
{
    /*
     * 当前 Core 内部继续按照 ubLength_ 分 Tile。
     * 最后一块自动收敛为剩余元素数（Tiling 保证其为 16 个元素的整数倍，
     * 满足 32B 数据块对齐）。
     */
    int64_t progress = 0;

    while (progress < blockLength_) {
        int64_t currentNum = blockLength_ - progress;

        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }

        CopyIn(progress, currentNum);

        Compute(currentNum);

        CopyOut(progress, currentNum);

        progress += currentNum;
    }
}

} // namespace NsRelu

#endif // RELU_H

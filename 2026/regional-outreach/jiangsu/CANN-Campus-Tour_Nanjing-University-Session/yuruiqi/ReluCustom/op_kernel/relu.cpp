/*!
 * \file relu.cpp
 * \brief Relu 算子 Kernel 侧实现（Ascend C 框架）。
 *
 * 算子语义：y = max(0, x)，逐元素线性整流。
 *   - 输入 x / 输出 y：float16 (half)，ND 数据格式，支持 4D shape [N4, N3, N2, N1]。
 *
 * 数据流：GM(x) -> UB(xLocal) -> AscendC::Relu -> UB(yLocal) -> GM(y)
 * 编程范式：CopyIn -> Compute -> CopyOut 三段式流水线，双缓冲（BUFFER_NUM = 2）。
 * 多核切分：blockLength = totalLength / GetBlockNum()，按 GetBlockIdx() 设置每核 GM 起始地址。
 */
#include "kernel_operator.h"
#include "../op_host/relu_tiling.h"

namespace NsRelu {

using namespace AscendC;

template <typename DT_X>
class Relu {
public:
    __aicore__ inline Relu() {}

    __aicore__ inline void Init(__gm__ uint8_t *x, __gm__ uint8_t *y, uint32_t totalLength, uint32_t tileNum)
    {
        ascendc_assert(tileNum != 0, "tileNum can not be zero.\n");
        // 每核处理的数据长度（多核并行切分）
        this->blockLength = totalLength / AscendC::GetBlockNum();
        this->tileNum = tileNum;
        // 单次搬运/计算的元素个数（含双缓冲）
        this->tileLength = this->blockLength / this->tileNum / BUFFER_NUM;
        ascendc_assert(this->tileLength != 0, "tileLength can not be zero.\n");

        // 设置每个核的 Global Memory 起始地址（多核切分的关键逻辑）
        xGm.SetGlobalBuffer((__gm__ DT_X *)x + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        yGm.SetGlobalBuffer((__gm__ DT_X *)y + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);

        // 为队列分配 UB 内存（单位：字节）
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileLength * sizeof(DT_X));
    }

    __aicore__ inline void Process()
    {
        // 双缓冲，循环次数需翻倍
        int32_t loopCount = this->tileNum * BUFFER_NUM;
        for (int32_t i = 0; i < loopCount; ++i) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        // 从 VECIN 队列分配输入 Tensor
        LocalTensor<DT_X> xLocal = inQueueX.AllocTensor<DT_X>();
        // 将第 progress 块从 GM 搬入 UB
        DataCopy(xLocal, xGm[progress * this->tileLength], this->tileLength);
        // 入队 VECIN
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        // 从 VECIN 队列取出输入
        LocalTensor<DT_X> xLocal = inQueueX.DeQue<DT_X>();
        // 从 VECOUT 队列分配输出
        LocalTensor<DT_X> yLocal = outQueueY.AllocTensor<DT_X>();
        // 核心计算：y = max(0, x)
        AscendC::Relu(yLocal, xLocal, this->tileLength);
        // 输出入队 VECOUT
        outQueueY.EnQue<DT_X>(yLocal);
        // 释放输入 Tensor 以便复用
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        // 从 VECOUT 队列取出输出
        LocalTensor<DT_X> yLocal = outQueueY.DeQue<DT_X>();
        // 将第 progress 块从 UB 搬回 GM
        DataCopy(yGm[progress * this->tileLength], yLocal, this->tileLength);
        // 释放输出 Tensor 以便复用
        outQueueY.FreeTensor(yLocal);
    }

private:
    static constexpr int32_t BUFFER_NUM = 2;  // 双缓冲数
    TPipe pipe;
    // 输入队列（VECIN）
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueX;
    // 输出队列（VECOUT）
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueueY;
    GlobalTensor<DT_X> xGm;
    GlobalTensor<DT_X> yGm;
    uint32_t blockLength;  // 每核处理的元素数
    uint32_t tileNum;      // 单核内分块数
    uint32_t tileLength;   // 单核内每块元素数
};

}  // namespace NsRelu

extern "C" __global__ __aicore__ void relu(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *workspace,
                                           __gm__ uint8_t *tiling)
{
    AscendC::InitSocState();

    REGISTER_TILING_DEFAULT(ReluTilingData);  // 注册 TilingData 结构体类型
    GET_TILING_DATA(tilingData, tiling);      // 反序列化 tiling 参数为结构体实例

    NsRelu::Relu<half> op;  // float16 (half) 实现
    op.Init(x, y, tilingData.totalLength, tilingData.tileNum);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}

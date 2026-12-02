#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;  // 双缓冲队列深度

/**
 * ReLU 自定义算子 kernel：y = max(x, 0)
 * 数据类型: float16, Format: ND, 形状: [N4, N3, N2, N1]（按一维元素流处理）
 */
class KernelRelu {
public:
    __aicore__ inline KernelRelu() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t totalLength, uint32_t tileLength)
    {
        this->totalLength = totalLength;

        // 多核切分：每个核处理一段连续元素，最后一个核承担余数
        uint32_t blockNum = GetBlockNum();
        uint32_t blockIdx = GetBlockIdx();
        this->blockLength = totalLength / blockNum;
        uint32_t startIdx = blockIdx * this->blockLength;
        if (blockIdx == blockNum - 1) {
            this->blockLength = totalLength - startIdx;  // 最后一个核处理全部余数
        }
        this->startIdx = startIdx;

        // 分块参数：整数块 + 尾块
        this->tileLength = tileLength;
        this->tileNum = this->blockLength / tileLength;
        this->tailLength = this->blockLength % tileLength;

        xGm.SetGlobalBuffer((__gm__ half*)x + this->startIdx, this->blockLength);
        yGm.SetGlobalBuffer((__gm__ half*)y + this->startIdx, this->blockLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        // 整数块，双流水
        for (int32_t i = 0; i < this->tileNum; i++) {
            CopyIn(i, this->tileLength, false);
            Compute(i, this->tileLength);
            CopyOut(i, this->tileLength, false);
        }
        // 尾块
        if (this->tailLength > 0) {
            CopyIn(this->tileNum, this->tailLength, true);
            Compute(this->tileNum, this->tailLength);
            CopyOut(this->tileNum, this->tailLength, true);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress, uint32_t count, bool isTail)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        if (isTail) {
            // 尾块按字节搬运，避免对齐要求
            DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(half)), 0, 0};
            DataCopy(xLocal, xGm[progress * this->tileLength], params);
        } else {
            DataCopy(xLocal, xGm[progress * this->tileLength], count);
        }
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int32_t progress, uint32_t count)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();

        // ReLU: y = max(x, 0)
        Maxs(yLocal, xLocal, static_cast<half>(0.0f), count);

        outQueueY.EnQue<half>(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress, uint32_t count, bool isTail)
    {
        LocalTensor<half> yLocal = outQueueY.DeQue<half>();
        if (isTail) {
            DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(half)), 0, 0};
            DataCopy(yGm[progress * this->tileLength], yLocal, params);
        } else {
            DataCopy(yGm[progress * this->tileLength], yLocal, count);
        }
        outQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;

    uint32_t totalLength = 0;
    uint32_t blockLength = 0;
    uint32_t startIdx = 0;
    uint32_t tileLength = 0;
    uint32_t tileNum = 0;
    uint32_t tailLength = 0;
};

// kernel 入口，函数名与 op_host 中注册的算子名保持一致
extern "C" __global__ __aicore__ void relu_custom(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelRelu op;
    op.Init(x, y, tilingData.totalLength, tilingData.tileLength);
    op.Process();
}

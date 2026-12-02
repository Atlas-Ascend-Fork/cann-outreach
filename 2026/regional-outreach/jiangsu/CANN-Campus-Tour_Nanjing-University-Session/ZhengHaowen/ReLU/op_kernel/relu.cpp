#include "relu_tiling.h"

#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2; // double buffer 深度

class KernelRelu {
public:
    __aicore__ inline KernelRelu() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t totalLength, uint32_t tileLength)
    {
        this->tileLength = tileLength;

        // 多核均匀切分：前 totalLength % blockNum 个核各多处理 1 个元素
        uint32_t blockIdx = GetBlockIdx();
        uint32_t blockNum = GetBlockNum();
        uint32_t perCore = totalLength / blockNum;
        uint32_t remain = totalLength % blockNum;
        coreStart = blockIdx * perCore + (blockIdx < remain ? blockIdx : remain);
        coreLength = perCore + (blockIdx < remain ? 1 : 0);

        xGm.SetGlobalBuffer((__gm__ half*)x + coreStart, coreLength);
        yGm.SetGlobalBuffer((__gm__ half*)y + coreStart, coreLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(zeroBuf, 1, tileLength * sizeof(half));
        // 全 0 tensor，用于 ReLU: y = max(x, 0)
        LocalTensor<half> zeroLocal = zeroBuf.Get<half>();
        Duplicate(zeroLocal, half(0), tileLength);
    }

    __aicore__ inline void Process()
    {
        uint32_t loopCount = coreLength / tileLength;
        uint32_t tail = coreLength % tileLength;
        for (uint32_t i = 0; i < loopCount; i++) {
            CopyIn(i, tileLength);
            Compute(tileLength);
            CopyOut(i, tileLength);
        }
        if (tail > 0) { // 尾块：用 DataCopyPad 处理非 32B 对齐的长度
            CopyIn(loopCount, tail);
            Compute(tail);
            CopyOut(loopCount, tail);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t tileIdx, uint32_t len)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        DataCopyExtParams copyParams{1, len * sizeof(half), 0, 0, 0};
        DataCopyPad(xLocal, xGm[tileIdx * tileLength], copyParams);
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(uint32_t len)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();
        LocalTensor<half> zeroLocal = zeroBuf.Get<half>();

        // ReLU: y = max(x, 0)，逐元素计算
        Max(yLocal, xLocal, zeroLocal, len);

        outQueueY.EnQue<half>(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(uint32_t tileIdx, uint32_t len)
    {
        LocalTensor<half> yLocal = outQueueY.DeQue<half>();
        DataCopyExtParams copyParams{1, len * sizeof(half), 0, 0, 0};
        DataCopyPad(yGm[tileIdx * tileLength], yLocal, copyParams);
        outQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    TBuf<QuePosition::VECCALC> zeroBuf;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    uint32_t tileLength = 0;
    uint32_t coreStart = 0; // 本核负责数据的起始偏移
    uint32_t coreLength = 0;
};

// 核函数入口：一个输入 x，一个输出 y
extern "C" __global__ __aicore__ void relu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelRelu op;
    op.Init(x, y, tilingData.totalLength, tilingData.tileLength);
    if (TILING_KEY_IS(1)) {
        op.Process();
    }
}

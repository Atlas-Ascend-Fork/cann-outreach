// Relu 算子 Kernel 侧实现（AscendC）
// 功能：y = max(x, 0)，逐元素计算，float16，ND 格式，4 维 Shape
#include "kernel_operator.h"
#include "relu_tiling.h"

using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;  // 队列深度（双缓冲）
constexpr uint32_t PAD_NUM = 16;    // 16 个 half = 32B，用于对齐拷贝尾部

class KernelRelu {
public:
    __aicore__ inline KernelRelu() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ReluTilingData &tiling)
    {
        totalLength = tiling.totalLength;
        blockLength = tiling.blockLength;
        tileLength = tiling.tileLength;

        // 计算当前核负责的数据区间 [startIdx, startIdx + myLength)
        startIdx = GetBlockIdx() * blockLength;
        myLength = 0;
        if (startIdx < totalLength) {
            uint32_t remain = totalLength - startIdx;
            myLength = remain > blockLength ? blockLength : remain;
        }

        xGm.SetGlobalBuffer((__gm__ half *)x, totalLength);
        yGm.SetGlobalBuffer((__gm__ half *)y, totalLength);

        // 尾部拷贝按 32B 对齐向上取整，多预留 PAD_NUM 个元素防止越界
        pipe.InitBuffer(inQueue, BUFFER_NUM, (tileLength + PAD_NUM) * sizeof(half));
        pipe.InitBuffer(outQueue, BUFFER_NUM, (tileLength + PAD_NUM) * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        if (myLength == 0) {
            return;
        }
        int32_t loopCount = (myLength + tileLength - 1) / tileLength;
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline uint32_t ActualLen(int32_t progress)
    {
        uint32_t offset = startIdx + progress * tileLength;
        uint32_t remain = totalLength - offset;
        return remain > tileLength ? tileLength : remain;
    }

    // 非 32B 对齐长度按 32B 向上取整（half=2B，16 个元素为 32B）
    __aicore__ inline uint32_t Align32B(uint32_t len)
    {
        return (len + PAD_NUM - 1) / PAD_NUM * PAD_NUM;
    }

    __aicore__ inline void CopyIn(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueue.AllocTensor<half>();
        uint32_t copyLen = Align32B(ActualLen(progress));
        DataCopy(xLocal, xGm[startIdx + progress * tileLength], copyLen * sizeof(half));
        inQueue.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueue.DeQue<half>();
        LocalTensor<half> yLocal = outQueue.AllocTensor<half>();
        uint32_t len = ActualLen(progress);
        // Relu：y = max(x, 0)
        Maxs(yLocal, xLocal, static_cast<half>(0.0f), len);
        outQueue.EnQue<half>(yLocal);
        inQueue.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> yLocal = outQueue.DeQue<half>();
        uint32_t copyLen = Align32B(ActualLen(progress));
        DataCopy(yGm[startIdx + progress * tileLength], yLocal, copyLen * sizeof(half));
        outQueue.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;

    uint32_t totalLength = 0;
    uint32_t blockLength = 0;
    uint32_t tileLength = 0;
    uint32_t startIdx = 0;
    uint32_t myLength = 0;
};

// Kernel 入口，函数名与算子名（小写）保持一致
extern "C" __global__ __aicore__ void relu(GM_ADDR x, GM_ADDR y)
{
    KernelRelu op;
    GET_TILING_DATA(tilingData, x);
    op.Init(x, y, tilingData);
    op.Process();
}

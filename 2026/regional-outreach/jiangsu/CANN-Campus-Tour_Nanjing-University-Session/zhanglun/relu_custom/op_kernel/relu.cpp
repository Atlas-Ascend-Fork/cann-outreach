/**
 * Relu 算子 Kernel 侧实现（AscendC）
 * 计算公式：y = max(x, 0)
 * 数据类型：float16，数据格式：ND
 */
#include "kernel_operator.h"
#include "../op_host/relu_tiling.h"

using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;  // 双缓冲

class KernelRelu {
public:
    __aicore__ inline KernelRelu() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ReluTilingData &tiling)
    {
        totalLength = tiling.totalLength;
        blockLength = tiling.blockLength;
        tileLength = tiling.tileLength;
        tileNum = tiling.tileNum;

        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x) + GetBlockIdx() * blockLength,
                            blockLength);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y) + GetBlockIdx() * blockLength,
                            blockLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        int32_t loopCount = static_cast<int32_t>(tileNum);
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        DataCopy(xLocal, xGm[progress * tileLength], tileLength);
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();
        // y = max(x, 0)
        Maxs(yLocal, xLocal, static_cast<half>(0.0f), tileLength);
        outQueueY.EnQue<half>(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> yLocal = outQueueY.DeQue<half>();
        DataCopy(yGm[progress * tileLength], yLocal, tileLength);
        outQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueueY;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;

    uint32_t totalLength = 0;
    uint32_t blockLength = 0;
    uint32_t tileLength = 0;
    uint32_t tileNum = 0;
};

extern "C" __global__ __aicore__ void relu_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    ReluTilingData tilingData;
    GET_TILING_DATA(tilingData, tiling);
    KernelRelu op;
    op.Init(x, y, tilingData);
    op.Process();
}

// 除形状外无其他入参，提供空实现以适配框架符号
extern "C" __global__ __aicore__ void relu(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    relu_kernel(x, y, tiling);
}

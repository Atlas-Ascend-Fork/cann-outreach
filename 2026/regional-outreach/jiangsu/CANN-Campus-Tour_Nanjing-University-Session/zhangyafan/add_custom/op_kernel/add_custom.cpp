/**
 * add_custom 算子 Kernel 侧实现
 * 功能：z = x + y，逐元素加法
 * 数据类型：float16；数据格式：ND；Shape：2 维 [N2, N1]
 * 采用双缓冲（BUFFER_NUM = 2）流水，按 tile 分块搬运与计算。
 */

#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;  // double buffer 深度

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                uint32_t totalLength, uint32_t tileNum)
    {
        this->tileNum = tileNum;
        // 每个 AI Core 处理 blockLength 个元素，再分 tileNum 个 tile 循环处理
        blockLength = totalLength / GetBlockNum();
        tileLength = blockLength / tileNum;

        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x) +
                            GetBlockIdx() * blockLength, blockLength);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y) +
                            GetBlockIdx() * blockLength, blockLength);
        zGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(z) +
                            GetBlockIdx() * blockLength, blockLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        // 双缓冲：循环次数为 tileNum * BUFFER_NUM，保证流水满载
        int32_t loopCount = tileNum * BUFFER_NUM;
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
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        DataCopy(xLocal, xGm[progress * tileLength], tileLength);
        DataCopy(yLocal, yGm[progress * tileLength], tileLength);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        // 逐元素加法：z = x + y
        Add(zLocal, xLocal, yLocal, tileLength);

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[progress * tileLength], zLocal, tileLength);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    GlobalTensor<half> zGm;
    uint32_t blockLength = 0;  // 每个 Core 处理的元素数
    uint32_t tileLength = 0;   // 每个 tile 的元素数
    uint32_t tileNum = 0;      // 每个 Core 的 tile 数
};

// Kernel 入口函数，名称与算子名一致
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelAddCustom op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();
}

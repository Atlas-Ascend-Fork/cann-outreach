/**
 * add_custom 算子 kernel 实现：z = x + y（逐元素加法）
 * 数据类型：float16；数据格式：ND；shape：2维 [N1, N2]
 */
#include "kernel_operator.h"
#include "../op_host/add_custom_tiling.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;  // double buffer 深度

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    // 初始化：解析 tiling 信息，划分各核数据并分配队列
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z)
    {
        // 每个核处理的数据量
        this->blockLength = tiling.totalLength / GetBlockNum();
        // 每个核内部循环搬运的次数
        this->tileNum = tiling.tileNum;
        ASSERT(tileNum > 0 && "tileNum must be > 0");
        // 每次循环处理的数据量
        this->tileDataNum = blockLength / tileNum;

        xGm.SetGlobalBuffer((__gm__ half *)x + GetBlockIdx() * blockLength, blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + GetBlockIdx() * blockLength, blockLength);
        zGm.SetGlobalBuffer((__gm__ half *)z + GetBlockIdx() * blockLength, blockLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileDataNum * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, tileDataNum * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, tileDataNum * sizeof(half));
    }

    // 主流程：循环执行 搬入 -> 计算 -> 搬出
    __aicore__ inline void Process()
    {
        int32_t loopCount = this->tileNum;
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
        DataCopy(xLocal, xGm[progress * tileDataNum], tileDataNum);
        DataCopy(yLocal, yGm[progress * tileDataNum], tileDataNum);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        // 核心计算：z = x + y
        Add(zLocal, xLocal, yLocal, tileDataNum);

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[progress * tileDataNum], zLocal, tileDataNum);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    GlobalTensor<half> xGm, yGm, zGm;
    TilingData tiling;

    uint32_t blockLength = 0;  // 每个核处理的数据量
    uint32_t tileNum = 0;      // 循环次数
    uint32_t tileDataNum = 0;  // 每次循环处理的数据量
};

// 核函数入口
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelAdd op;
    op.Init(x, y, z);
    op.Process();
}

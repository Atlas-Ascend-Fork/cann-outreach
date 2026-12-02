#include "kernel_operator.h"

#include "relu_tiling.h"

using namespace AscendC;

constexpr int32_t TILE_LENGTH = 4096;  // 每次搬运/计算的元素数
constexpr int32_t BUFFER_NUM = 2;      // double buffer 深度

/**
 * Relu 算子 Kernel 实现：y = max(x, 0)
 * 输入/输出均为 float16，ND 格式，按一维元素流分片处理
 */
class KernelRelu {
 public:
    __aicore__ inline KernelRelu() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t totalLength)
    {
        this->totalLength = totalLength;
        this->tileNum = (totalLength + TILE_LENGTH - 1) / TILE_LENGTH;

        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x), totalLength);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y), totalLength);

        pipe.InitBuffer(inQueue, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(outQueue, BUFFER_NUM, TILE_LENGTH * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        for (int32_t i = 0; i < tileNum; i++) {
            tileLen = (i == tileNum - 1)
                          ? (totalLength - (tileNum - 1) * TILE_LENGTH)  // 末片处理余数
                          : TILE_LENGTH;
            CopyIn(i);
            Compute();
            CopyOut(i);
        }
    }

 private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueue.AllocTensor<half>();
        DataCopy(xLocal, xGm[progress * TILE_LENGTH], tileLen * sizeof(half));
        inQueue.EnQue(xLocal);
    }

    __aicore__ inline void Compute()
    {
        LocalTensor<half> xLocal = inQueue.DeQue<half>();
        LocalTensor<half> yLocal = outQueue.AllocTensor<half>();

        // ReLU: y = max(x, 0)
        Maxs(yLocal, xLocal, static_cast<half>(0), tileLen);

        outQueue.EnQue<half>(yLocal);
        inQueue.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> yLocal = outQueue.DeQue<half>();
        DataCopy(yGm[progress * TILE_LENGTH], yLocal, tileLen * sizeof(half));
        outQueue.FreeTensor(yLocal);
    }

 private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;

    uint32_t totalLength = 0;  // 元素总数
    uint32_t tileNum = 0;      // 分片数
    uint32_t tileLen = 0;      // 当前分片元素数
};

/**
 * Kernel 入口函数，与注册的算子名 Relu 对应
 */
extern "C" __global__ __aicore__ void Relu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelRelu op;
    op.Init(x, y, tilingData.totalLength);
    op.Process();
}

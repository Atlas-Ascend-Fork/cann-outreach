/**
 * add_custom 算子实现
 * 功能：z = x + y（逐元素加法）
 * Shape: [N2, N1]（2 维）  Dtype: float16  Format: ND
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;  // 双缓冲，提升数据搬运与计算并行度

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    /**
     * 初始化函数：完成 GM 地址传入、Tiling 参数解析以及 Pipe 内存管理初始化
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength, uint32_t tileNum)
    {
        this->blockLength = totalLength / GetBlockNum();
        this->tileNum = tileNum;
        this->tileDataNum = blockLength / tileNum;

        xGm.SetGlobalBuffer((__gm__ half *)x + GetBlockIdx() * this->blockLength, this->blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + GetBlockIdx() * this->blockLength, this->blockLength);
        zGm.SetGlobalBuffer((__gm__ half *)z + GetBlockIdx() * this->blockLength, this->blockLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileDataNum * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileDataNum * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileDataNum * sizeof(half));
    }

    /**
     * 核心计算函数：循环执行“搬入 -> 计算 -> 搬出”流水任务
     */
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
        DataCopy(xLocal, xGm[progress * this->tileDataNum], this->tileDataNum);
        DataCopy(yLocal, yGm[progress * this->tileDataNum], this->tileDataNum);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        Add(zLocal, xLocal, yLocal, this->tileDataNum);

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[progress * this->tileDataNum], zLocal, this->tileDataNum);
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

    uint32_t blockLength;   // 每个核处理的数据长度
    uint32_t tileNum;       // 每个核循环处理次数
    uint32_t tileDataNum;   // 每次循环处理的数据长度
};

/**
 * 核函数入口，Ascend C 算子内核实现入口
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelAdd op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();
}

/**
 * Host 侧调用封装：通过核函数调用方式 <<<blockDim, lctlHandle, stream>>> 启动算子
 */
void add_custom_do(uint32_t blockDim, GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling, void *stream)
{
    add_custom<<<blockDim, nullptr, stream>>>(x, y, z, nullptr, tiling);
}

#include "kernel_operator.h"
#include "add_custom_tiling.h"

constexpr int BUFFER_NUM = 2; // 双缓冲

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    // 初始化：totalLength 为元素总数，tileNum 为循环次数
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength, uint32_t tileNum)
    {
        this->blockLength = totalLength / GetBlockNum();
        this->tileNum = tileNum;
        // 单块搬运长度需 32 字节对齐（half 为 2 字节，故对齐 16 个元素）
        this->tileDataNum = this->blockLength / tileNum;
        this->tileDataNumAligned = (this->tileDataNum + 15) / 16 * 16;

        xGm.SetGlobalBuffer((__gm__ half *)x + this->blockLength * GetBlockNum(), this->blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + this->blockLength * GetBlockNum(), this->blockLength);
        zGm.SetGlobalBuffer((__gm__ half *)z + this->blockLength * GetBlockNum(), this->blockLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileDataNumAligned * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileDataNumAligned * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileDataNumAligned * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        for (int32_t i = 0; i < this->tileNum; i++) {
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
        DataCopy(xLocal, xGm[progress * this->tileDataNum], this->tileDataNumAligned * sizeof(half));
        DataCopy(yLocal, yGm[progress * this->tileDataNum], this->tileDataNumAligned * sizeof(half));
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        Add(zLocal, xLocal, yLocal, this->tileDataNumAligned);
        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[progress * this->tileDataNum], zLocal, this->tileDataNumAligned * sizeof(half));
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    GlobalTensor<half> xGm, yGm, zGm;
    uint32_t blockLength = 0;      // 每个核处理的数据量
    uint32_t tileNum = 0;          // 每核循环次数
    uint32_t tileDataNum = 0;      // 每次循环处理的数据量
    uint32_t tileDataNumAligned = 0; // 对齐后的数据量
};

// kernel 入口
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelAdd op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();
}

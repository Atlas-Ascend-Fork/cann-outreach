#include "kernel_operator.h"

constexpr int32_t BUFFER_NUM = 2; // double buffering

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength)
    {
        this->blockLength = totalLength / GetBlockNum();
        this->tileNum = this->blockLength / TILE_LENGTH;
        xGm.SetGlobalBuffer((__gm__ half *)x + GetBlockNum() * this->blockLength, this->blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + GetBlockNum() * this->blockLength, this->blockLength);
        zGm.SetGlobalBuffer((__gm__ half *)z + GetBlockNum() * this->blockLength, this->blockLength);
        pipe.InitBuffer(xQueue, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(yQueue, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(zQueue, BUFFER_NUM, TILE_LENGTH * sizeof(half));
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
        LocalTensor<half> xLocal = xQueue.AllocTensor<half>();
        LocalTensor<half> yLocal = yQueue.AllocTensor<half>();
        DataCopy(xLocal, xGm[progress * TILE_LENGTH], TILE_LENGTH);
        DataCopy(yLocal, yGm[progress * TILE_LENGTH], TILE_LENGTH);
        xQueue.EnQue(xLocal);
        yQueue.EnQue(yLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = xQueue.DeQue<half>();
        LocalTensor<half> yLocal = yQueue.DeQue<half>();
        LocalTensor<half> zLocal = zQueue.AllocTensor<half>();
        Add(zLocal, xLocal, yLocal, TILE_LENGTH);
        zQueue.EnQue<half>(zLocal);
        xQueue.FreeTensor(xLocal);
        yQueue.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> zLocal = zQueue.DeQue<half>();
        DataCopy(zGm[progress * TILE_LENGTH], zLocal, TILE_LENGTH);
        zQueue.FreeTensor(zLocal);
    }

private:
    static constexpr int TILE_LENGTH = 1024;
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> xQueue, yQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> zQueue;
    GlobalTensor<half> xGm, yGm, zGm;
    uint32_t blockLength = 0;
    uint32_t tileNum = 0;
};

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelAddCustom op;
    op.Init(x, y, z, tilingData.totalLength);
    op.Process();
}

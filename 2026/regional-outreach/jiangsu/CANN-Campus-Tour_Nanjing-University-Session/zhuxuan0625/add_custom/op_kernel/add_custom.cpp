#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;          // 双缓冲队列深度
constexpr int32_t TILE_LENGTH = 4096;      // 每个分片处理的元素个数

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    __aicore__ inline void Init(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z,
                                uint32_t totalLength)
    {
        this->totalLength = totalLength;

        // 多核切分：各核处理一段连续区间，处理余数时前面的核多承担一个元素
        uint32_t blockIdx = GetBlockIdx();
        uint32_t blockNum = GetBlockNum();
        this->blockLength = totalLength / blockNum;
        uint32_t remainLength = totalLength % blockNum;
        if (blockIdx < remainLength) {
            this->blockLength += 1;
            this->startOffset = blockIdx * this->blockLength;
        } else {
            this->startOffset = remainLength * (this->blockLength + 1) +
                                (blockIdx - remainLength) * this->blockLength;
        }
        this->tileNum = (this->blockLength + TILE_LENGTH - 1) / TILE_LENGTH;

        xGm.SetGlobalBuffer((__gm__ half *)x + this->startOffset, this->blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + this->startOffset, this->blockLength);
        zGm.SetGlobalBuffer((__gm__ half *)z + this->startOffset, this->blockLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, TILE_LENGTH * sizeof(half));
    }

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
    __aicore__ inline uint32_t TileLen(int32_t progress) const
    {
        uint32_t len = TILE_LENGTH;
        if (progress == tileNum - 1 && blockLength % TILE_LENGTH != 0) {
            len = blockLength % TILE_LENGTH;
        }
        return len;
    }

    __aicore__ inline void CopyIn(int32_t progress)
    {
        uint32_t len = TileLen(progress);
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        DataCopy(xLocal, xGm[progress * TILE_LENGTH], len);
        DataCopy(yLocal, yGm[progress * TILE_LENGTH], len);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        uint32_t len = TileLen(progress);
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        // z = x + y，逐元素相加
        Add(zLocal, xLocal, yLocal, len);

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        uint32_t len = TileLen(progress);
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[progress * TILE_LENGTH], zLocal, len);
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

    uint32_t totalLength = 0;  // 元素总数
    uint32_t blockLength = 0;  // 本核处理长度
    uint32_t startOffset = 0;  // 本核起始偏移
    uint32_t tileNum = 0;      // 本核内分片数
};

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelAdd op;
    op.Init(x, y, z, tilingData.totalLength);
    op.Process();
}

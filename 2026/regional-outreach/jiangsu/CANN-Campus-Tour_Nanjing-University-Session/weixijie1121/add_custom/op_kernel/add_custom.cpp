// Kernel 侧实现：z = x + y（float16），采用流水线双缓冲 + 尾块处理
#include "add_custom_tiling.h"
#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;  // double buffer 深度

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                uint32_t totalLength, uint32_t tileLength, uint32_t tailLength)
    {
        this->totalLength = totalLength;
        this->tileLength = tileLength;
        this->tailLength = tailLength;
        // 完整块数量：不含尾块
        this->fullLoop = (tailLength == 0) ? (totalLength / tileLength) : (totalLength / tileLength);

        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x), totalLength);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y), totalLength);
        zGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(z), totalLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        for (int32_t i = 0; i < fullLoop; i++) {
            CopyIn(i, tileLength);
            Compute(i, tileLength);
            CopyOut(i, tileLength);
        }
        // 尾块：长度非对齐，使用 DataCopyPad 处理
        if (tailLength > 0) {
            CopyInPad(fullLoop, tailLength);
            Compute(fullLoop, tileLength);  // 按 tileLength 对齐长度做加法，多余部分被覆盖后裁掉
            CopyOutPad(fullLoop, tailLength);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress, uint32_t length)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        DataCopy(xLocal, xGm[progress * tileLength], length);
        DataCopy(yLocal, yGm[progress * tileLength], length);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void CopyInPad(int32_t progress, uint32_t length)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        DataCopyPad(xLocal, xGm[progress * tileLength], {1, static_cast<uint16_t>(length * sizeof(half)), 0, 0});
        DataCopyPad(yLocal, yGm[progress * tileLength], {1, static_cast<uint16_t>(length * sizeof(half)), 0, 0});
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(int32_t progress, uint32_t length)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        Add(zLocal, xLocal, yLocal, length);

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress, uint32_t length)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[progress * tileLength], zLocal, length);
        outQueueZ.FreeTensor(zLocal);
    }

    __aicore__ inline void CopyOutPad(int32_t progress, uint32_t length)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopyPad(zGm[progress * tileLength], zLocal, {1, static_cast<uint16_t>(length * sizeof(half)), 0, 0});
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
    uint32_t totalLength = 0;
    uint32_t tileLength = 0;
    uint32_t tailLength = 0;
    int32_t fullLoop = 0;
};

// 算子入口函数，tiling 由 Host 侧 TilingFunc 生成
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelAdd op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileLength, tilingData.tailLength);
    op.Process();
}

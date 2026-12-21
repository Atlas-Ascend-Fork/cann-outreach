/**
 * add_custom 算子 Kernel 侧实现。
 * 功能：逐元素加法 z = x + y，支持 float16 二维 ND 张量。
 */
#include "kernel_operator.h"

namespace AddCustomKernel {
    constexpr int32_t BUFFER_NUM = 2;
    constexpr int32_t BLOCK_DIM = 32 * 1024;

    class KernelAddCustom {
    public:
        __aicore__ inline KernelAddCustom() {}

        __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength, uint32_t tileNum)
        {
            uint32_t tileLength = (totalLength + tileNum - 1) / tileNum;
            uint32_t alignTileLength = (tileLength + BLOCK_DIM - 1) / BLOCK_DIM * BLOCK_DIM;

            xGm.SetGlobalBuffer((__half *)x, alignTileLength);
            yGm.SetGlobalBuffer((__half *)y, alignTileLength);
            zGm.SetGlobalBuffer((__half *)z, alignTileLength);

            xLocal.Enqueue(TPBuf::TBUF, tileLength * sizeof(__half));
            yLocal.Enqueue(TPBuf::TBUF, tileLength * sizeof(__half));
            zLocal.Enqueue(TPBuf::TBUF, tileLength * sizeof(__half));

            pipeX.SetGlobalBuffer(xLocal, tileLength);
            pipeY.SetGlobalBuffer(yLocal, tileLength);
            pipeZ.SetGlobalBuffer(zLocal, tileLength);

            totalTileNum = tileNum;
            singleTileLength = tileLength;
        }

        __aicore__ inline void Process()
        {
            for (uint32_t i = 0; i < totalTileNum; i++) {
                uint32_t offset = i * singleTileLength;
                uint32_t currentLength = (i == totalTileNum - 1) ? lastTileLength : singleTileLength;

                CopyIn(i, offset, currentLength);
                Compute(currentLength);
                CopyOut(i, offset, currentLength);
            }
        }

    private:
        __aicore__ inline void CopyIn(uint32_t index, uint32_t offset, uint32_t length)
        {
            LocalTensor<__half> xLocalTensor = pipeX.AllocTensor<__half>();
            LocalTensor<__half> yLocalTensor = pipeY.AllocTensor<__half>();

            DataCopy(xLocalTensor, xGm[offset], length);
            DataCopy(yLocalTensor, yGm[offset], length);

            pipeX.EnQue(xLocalTensor);
            pipeY.EnQue(yLocalTensor);
        }

        __aicore__ inline void Compute(uint32_t length)
        {
            LocalTensor<__half> xLocalTensor = pipeX.DeQue<__half>();
            LocalTensor<__half> yLocalTensor = pipeY.DeQue<__half>();
            LocalTensor<__half> zLocalTensor = pipeZ.AllocTensor<__half>();

            Add(zLocalTensor, xLocalTensor, yLocalTensor, length);

            pipeZ.EnQue(zLocalTensor);
            pipeX.FreeTensor(xLocalTensor);
            pipeY.FreeTensor(yLocalTensor);
        }

        __aicore__ inline void CopyOut(uint32_t index, uint32_t offset, uint32_t length)
        {
            LocalTensor<__half> zLocalTensor = pipeZ.DeQue<__half>();

            DataCopy(zGm[offset], zLocalTensor, length);

            pipeZ.FreeTensor(zLocalTensor);
        }

    private:
        TPBuf xLocal;
        TPBuf yLocal;
        TPBuf zLocal;

        TPIPE<__half> pipeX;
        TPIPE<__half> pipeY;
        TPIPE<__half> pipeZ;

        GlobalTensor<__half> xGm;
        GlobalTensor<__half> yGm;
        GlobalTensor<__half> zGm;

        uint32_t totalTileNum;
        uint32_t singleTileLength;
        uint32_t lastTileLength;
    };
}

extern "C" __global__ __aicore__ void add_custom_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    AddCustomKernel::KernelAddCustom op;
    op.Init(x, y, z, tilingData->totalLength, tilingData->tileNum);
    op.Process();
}
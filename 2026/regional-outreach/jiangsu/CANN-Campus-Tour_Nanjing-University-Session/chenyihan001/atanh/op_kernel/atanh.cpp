/**
 * atanh operator - AscendC kernel
 *
 *   y = atanh(x), elementwise
 *   data type : float16 (half)
 *   format    : ND, 4-D shape [N4,N3,N2,N1]; the kernel treats the
 *               contiguous data as one flat array of elements.
 */
#include "kernel_operator.h"
#include "atanh_tiling.h"

using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;  // double buffering for the in/out queues

extern "C" __global__ __aicore__ void atanh(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    // read the tiling parameters computed on the host
    GET_TILING_DATA(tilingData, tiling);

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    TQue<QuePosition::VECCALC, 1> tmpQue;

    GlobalTensor<float16_t> xGm;
    GlobalTensor<float16_t> yGm;

    // ---- this core's data range (even split; last core takes the remainder) ----
    uint32_t coreIdx = GetBlockIdx();
    uint32_t coreLength = tilingData.blockLength;
    if (coreIdx * tilingData.blockLength + tilingData.blockLength > tilingData.totalLength) {
        coreLength = tilingData.totalLength - coreIdx * tilingData.blockLength;
    }
    uint32_t dataOffset = coreIdx * tilingData.blockLength;

    xGm.SetGlobalBuffer((__gm__ float16_t*)x + dataOffset, coreLength);
    yGm.SetGlobalBuffer((__gm__ float16_t*)y + dataOffset, coreLength);

    // ---- UB buffers ----
    pipe.InitBuffer(inQueueX, BUFFER_NUM, tilingData.tileLength * sizeof(float16_t));
    pipe.InitBuffer(outQueueY, BUFFER_NUM, tilingData.tileLength * sizeof(float16_t));
    // temp space required by the AscendC::Atanh advanced API (size from host tiling)
    pipe.InitBuffer(tmpQue, 1, tilingData.tmpBufferSize);
    LocalTensor<uint8_t> sharedTmpBuffer = tmpQue.AllocTensor<uint8_t>();

    // ---- tile loop: GM -> UB, Atanh, UB -> GM (3-stage pipeline) ----
    uint32_t thisTileNum = (coreLength + tilingData.tileLength - 1) / tilingData.tileLength;
    for (uint32_t i = 0; i < thisTileNum; ++i) {
        uint32_t count = tilingData.tileLength;
        if (i * tilingData.tileLength + tilingData.tileLength > coreLength) {
            count = coreLength - i * tilingData.tileLength;  // tail tile
        }

        // CopyIn
        LocalTensor<float16_t> xLocal = inQueueX.AllocTensor<float16_t>();
        DataCopy(xLocal, xGm[i * tilingData.tileLength], count);
        inQueueX.EnQue(xLocal);

        // Compute: y = atanh(x)
        xLocal = inQueueX.DeQue<float16_t>();
        LocalTensor<float16_t> yLocal = outQueueY.AllocTensor<float16_t>();
        Atanh(yLocal, xLocal, sharedTmpBuffer, count);
        outQueueY.EnQue(yLocal);
        inQueueX.FreeTensor(xLocal);

        // CopyOut
        yLocal = outQueueY.DeQue<float16_t>();
        DataCopy(yGm[i * tilingData.tileLength], yLocal, count);
        outQueueY.FreeTensor(yLocal);
    }
}

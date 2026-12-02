/*
 * add_custom 算子 Kernel 侧实现（Ascend C）
 * 功能：z = x + y，逐元素加法
 * dtype: float16，format: ND
 */
#include "kernel_operator.h"

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling)
{
    using namespace AscendC;

    if (GetBlockIdx() != 0) {
        return; // 单核处理
    }

    AddCustomTilingData __local__ *tilingData = reinterpret_cast<AddCustomTilingData __local__ *>(tiling);
    uint32_t totalLength = tilingData->totalLength;
    uint32_t tileLength = tilingData->tileLength;

    TPipe pipe;
    GlobalTensor<half> gx, gy, gz;
    gx.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x), totalLength);
    gy.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y), totalLength);
    gz.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(z), totalLength);

    // 申请 UB 内存：x、y 输入各一份，z 输出一份
    TQue<QuePosition::VECIN, 2> inQueueX, inQueueY;
    TQue<QuePosition::VECOUT, 2> outQueueZ;
    pipe.InitBuffer(inQueueX, 2, tileLength * sizeof(half));
    pipe.InitBuffer(inQueueY, 2, tileLength * sizeof(half));
    pipe.InitBuffer(outQueueZ, 2, tileLength * sizeof(half));

    // 分块循环：CopyIn -> Compute -> CopyOut
    uint32_t loopCount = (totalLength + tileLength - 1) / tileLength;
    for (uint32_t i = 0; i < loopCount; i++) {
        uint32_t offset = i * tileLength;
        uint32_t curLength = (i == loopCount - 1) ? (totalLength - offset) : tileLength;

        // --- CopyIn ---
        LocalTensor<half> lx = inQueueX.AllocTensor<half>();
        LocalTensor<half> ly = inQueueY.AllocTensor<half>();
        DataCopy(lx, gx[offset], curLength);
        DataCopy(ly, gy[offset], curLength);
        inQueueX.EnQue(lx);
        inQueueY.EnQue(ly);

        // --- Compute ---
        LocalTensor<half> lxDeq = inQueueX.DeQue<half>();
        LocalTensor<half> lyDeq = inQueueY.DeQue<half>();
        LocalTensor<half> lz = outQueueZ.AllocTensor<half>();
        Add(lz, lxDeq, lyDeq, curLength);
        outQueueZ.EnQue<half>(lz);
        inQueueX.FreeTensor(lxDeq);
        inQueueY.FreeTensor(lyDeq);

        // --- CopyOut ---
        LocalTensor<half> lzDeq = outQueueZ.DeQue<half>();
        DataCopy(gz[offset], lzDeq, curLength);
        outQueueZ.FreeTensor(lzDeq);
    }
}

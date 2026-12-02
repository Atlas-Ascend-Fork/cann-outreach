#include "kernel_operator.h"
#include "atanh_tiling.h"

constexpr uint32_t TILE_NUM = 1;  // 单次算完；数据量过大时可增大并分块

extern "C" __global__ __aicore__ void atanh(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    uint32_t total = tilingData.totalLength;
    uint32_t tileLen = tilingData.tileLength;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, TILE_NUM> inQueue;
    AscendC::TQue<AscendC::TPosition::VECOUT, TILE_NUM> outQueue;
    pipe.InitBuffer(inQueue, TILE_NUM, tileLen * sizeof(half));
    pipe.InitBuffer(outQueue, TILE_NUM, tileLen * sizeof(half));

    AscendC::GlobalTensor<half> xGm, yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y));

    // 分块循环处理 [N4*N3*N2*N1] 个元素
    for (uint32_t i = 0; i < total; i += tileLen) {
        uint32_t len = (i + tileLen <= total) ? tileLen : (total - i);

        // GM -> UB
        AscendC::LocalTensor<half> xLocal = inQueue.AllocTensor<half>();
        AscendC::DataCopy(xLocal, xGm[i], len);
        inQueue.EnQue(xLocal);
        AscendC::LocalTensor<half> xDeq = inQueue.DeQue<half>();

        // 计算 y = atanh(x)，float16 向量指令
        AscendC::LocalTensor<half> yLocal = outQueue.AllocTensor<half>();
        AscendC::Atanh(yLocal, xDeq, len);

        // UB -> GM
        outQueue.EnQue(yLocal);
        inQueue.FreeTensor(xDeq);
        AscendC::LocalTensor<half> yDeq = outQueue.DeQue<half>();
        AscendC::DataCopy(yGm[i], yDeq, len);
        outQueue.FreeTensor(yDeq);
    }
}

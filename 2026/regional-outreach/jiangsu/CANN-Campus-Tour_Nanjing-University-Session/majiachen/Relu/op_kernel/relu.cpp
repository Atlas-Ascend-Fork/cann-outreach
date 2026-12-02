#include "kernel_operator.h"

using namespace AscendC;

constexpr int BUFFER_NUM = 2; // 双缓冲

extern "C" __global__ __aicore__ void relu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    // ---------- 解析 tiling ----------
    __gm__ uint32_t *tilingData = reinterpret_cast<__gm__ uint32_t *>(tiling);
    uint32_t totalLength = tilingData[0];
    uint32_t tileLength  = tilingData[1];
    uint32_t blockLength = tilingData[2];
    uint32_t coreNum     = tilingData[3];

    if (GetBlockIdx() >= coreNum) {
        return;
    }

    // 计算当前核负责的区间 [start, end)
    uint32_t perCore = blockLength / coreNum; // 与 tiling 保持一致的粗略切分
    perCore = tileLength;                     // 每核至少处理 tileLength
    uint32_t start = GetBlockIdx() * perCore;
    uint32_t end = start + perCore;
    if (end > totalLength) {
        end = totalLength;
    }
    if (start >= end) {
        return;
    }
    uint32_t length = end - start;

    // ---------- 声明全局内存 ----------
    GlobalTensor<half> xGm, yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x) + start);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y) + start);

    // ---------- 声明管道与局部内存 ----------
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    TBuf<QuePosition::VECCALC> tmpBuf;

    pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
    pipe.InitBuffer(outQueueY, BUFFER_NUM, tileLength * sizeof(half));
    pipe.InitBuffer(tmpBuf, tileLength * sizeof(half));

    LocalTensor<half> zeroTensor = tmpBuf.Get<half>();
    Duplicate(zeroTensor, static_cast<half>(0.0f), tileLength);

    // ---------- 主循环: copy in -> max(x, 0) -> copy out ----------
    uint32_t offset = 0;
    while (offset < length) {
        uint32_t curLen = (offset + tileLength <= length) ? tileLength : (length - offset);

        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        DataCopy(xLocal, xGm[offset], curLen);
        inQueueX.EnQue(xLocal);

        LocalTensor<half> xDeq = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();

        Max(yLocal, xDeq, zeroTensor, curLen); // relu(x) = max(x, 0)

        outQueueY.EnQue<half>(yLocal);
        inQueueX.FreeTensor(xDeq);

        LocalTensor<half> yDeq = outQueueY.DeQue<half>();
        DataCopy(yGm[offset], yDeq, curLen);
        outQueueY.FreeTensor(yDeq);

        offset += curLen;
    }
    PipeBarrier<SYNC_ALL>();
}

/*
 * atanh 算子 Kernel 侧实现（AI Core / AIV）
 * 输入 x：float16，形状 [N4, N3, N2, N1]，ND
 * 输出 y：y = atanh(x)
 */
#include "kernel_operator.h"
#include "atanh_tiling.h"

using namespace AscendC;

constexpr uint32_t DEFAULT_BUFFER_NUM = 2;  // double buffer

class KernelAtanh {
public:
    __aicore__ inline KernelAtanh() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const AtanhTilingData *tiling)
    {
        this->totalLength = tiling->totalLength;
        this->perCoreLength = tiling->perCoreLength;
        this->tileLength = tiling->tileLength;
        this->bufferNum = tiling->bufferNum;
        this->blockIdx = GetBlockIdx();

        // 当前 Core 的数据起始下标，超出总数则该 Core 无需处理
        uint32_t startIdx = blockIdx * perCoreLength;
        if (startIdx >= totalLength) {
            this->procLength = 0;
            tileNum = 0;
            return;
        }
        this->procLength = (perCoreLength < (totalLength - startIdx)) ?
                            perCoreLength : (totalLength - startIdx);
        this->lastTileLength = procLength % tileLength;
        tileNum = procLength / tileLength;
        if (lastTileLength != 0) {
            tileNum += 1;
        } else {
            lastTileLength = tileLength;
        }

        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x) + startIdx, procLength);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y) + startIdx, procLength);

        pipe.InitBuffer(inQueueX, bufferNum, tileLength * sizeof(half));
        pipe.InitBuffer(outQueueY, bufferNum, tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        for (int32_t i = 0; i < tileNum; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        uint32_t copyLength = (progress == tileNum - 1) ? lastTileLength : tileLength;
        DataCopy(xLocal, xGm[progress * tileLength], copyLength);
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();
        uint32_t computeLength = (progress == tileNum - 1) ? lastTileLength : tileLength;
        // AscendC 高阶 API：逐元素计算反双曲正切
        Atanh(yLocal, xLocal, computeLength);
        outQueueY.EnQue<half>(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> yLocal = outQueueY.DeQue<half>();
        uint32_t copyLength = (progress == tileNum - 1) ? lastTileLength : tileLength;
        DataCopy(yGm[progress * tileLength], yLocal, copyLength);
        outQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, DEFAULT_BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, DEFAULT_BUFFER_NUM> outQueueY;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;

    uint32_t totalLength = 0;
    uint32_t perCoreLength = 0;
    uint32_t tileLength = 0;
    uint32_t bufferNum = DEFAULT_BUFFER_NUM;
    uint32_t procLength = 0;
    uint32_t lastTileLength = 0;
    int32_t tileNum = 0;
    uint32_t blockIdx = 0;
};

// 算子入口：输入 x、输出 y、workspace、tiling
extern "C" __global__ __aicore__ void atanh(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(MULTIPLE_CORES);
    KernelAtanh op;
    op.Init(x, y, reinterpret_cast<const AtanhTilingData *>(tiling));
    op.Process();
}

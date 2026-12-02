#include "kernel_operator.h"
#include "atanh_tiling.h"

using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;  // 双 buffer，搬运与计算流水并行

/**
 * atanh 算子 Kernel 侧实现
 * 输入 x：float16，4 维 ND shape [N4, N3, N2, N1]
 * 输出 y：y = atanh(x)
 */
class KernelAtanh {
public:
    __aicore__ inline KernelAtanh() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const AtanhTilingData& tiling)
    {
        this->totalSize = tiling.totalSize;
        this->perCoreSize = tiling.perCoreSize;
        this->tileLength = tiling.tileLength;

        this->blockIdx = GetBlockIdx();
        uint64_t start = blockIdx * perCoreSize;
        if (start >= totalSize) {
            this->coreSize = 0;  // 核数多于实际数据量时，部分核不参与计算
            return;
        }
        this->coreSize = (start + perCoreSize <= totalSize) ? perCoreSize : (totalSize - start);

        xGm.SetGlobalBuffer((__gm__ half*)x + start, coreSize);
        yGm.SetGlobalBuffer((__gm__ half*)y + start, coreSize);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        if (coreSize == 0) {
            return;
        }
        uint32_t tileNum = (coreSize + tileLength - 1) / tileLength;
        for (uint32_t i = 0; i < tileNum; i++) {
            uint32_t len = (i == tileNum - 1) ? (coreSize - (tileNum - 1) * tileLength) : tileLength;
            CopyIn(i, len);
            Compute(len);
            CopyOut(i, len);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t tileIdx, uint32_t len)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        DataCopy(xLocal, xGm[tileIdx * tileLength], len * sizeof(half));
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(uint32_t len)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();
        // AscendC 高阶 API：y = atanh(x)，逐元素反双曲正切
        Atanh(xLocal, yLocal, len);
        inQueueX.FreeTensor(xLocal);
        outQueueY.EnQue(yLocal);
    }

    __aicore__ inline void CopyOut(uint32_t tileIdx, uint32_t len)
    {
        LocalTensor<half> yLocal = outQueueY.DeQue<half>();
        DataCopy(yGm[tileIdx * tileLength], yLocal, len * sizeof(half));
        outQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;

    uint32_t totalSize = 0;    // 输入总元素个数
    uint32_t perCoreSize = 0;  // 每核处理元素个数
    uint32_t tileLength = 0;   // 单 tile 元素个数
    uint32_t coreSize = 0;     // 本核实际处理元素个数
    uint32_t blockIdx = 0;
};

/**
 * Kernel 入口：函数名与算子名 atanh 一致（小写）
 */
extern "C" __global__ __aicore__ void atanh(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelAtanh op;
    op.Init(x, y, tilingData);
    if (TILING_KEY_IS(0)) {
        op.Process();
    }
}

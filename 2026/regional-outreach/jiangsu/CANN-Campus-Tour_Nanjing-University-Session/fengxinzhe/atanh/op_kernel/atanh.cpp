/*
 * atanh 算子 - device 侧实现（AscendC）
 * 输入:  x, float16, ND, 形状 [N4, N3, N2, N1]
 * 输出:  y, float16, ND, 形状同 x
 * 公式:  atanh(x) = 0.5 * (ln(1 + x) - ln(1 - x))
 */
#include "kernel_operator.h"
#include "atanh_tiling.h"
#include "build.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = ATANH_BUFFER_NUM; // 双缓存

class KernelAtanh {
public:
    __aicore__ inline KernelAtanh() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t totalLength, uint32_t tileLength)
    {
        this->blockLength = totalLength / GetBlockNum();
        this->tileLength = tileLength;
        this->tileNum = this->blockLength / tileLength; // 每核循环次数
        this->tailLength = this->blockLength % tileLength;

        xGm.SetGlobalBuffer((__gm__ half *)x + GetBlockIdx() * this->blockLength, this->blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + GetBlockIdx() * this->blockLength, this->blockLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(tmpBuf1, tileLength * sizeof(half));
        pipe.InitBuffer(tmpBuf2, tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        // 主循环 + 尾块
        int32_t loopCount = tileNum + (tailLength > 0 ? 1 : 0);
        for (int32_t i = 0; i < loopCount; i++) {
            uint32_t len = (i < tileNum) ? tileLength : tailLength;
            CopyIn(i, len);
            Compute(len);
            CopyOut(i, len);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress, uint32_t len)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        DataCopy(xLocal, xGm[progress * tileLength], len);
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(uint32_t len)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();
        LocalTensor<half> t1 = tmpBuf1.Get<half>();
        LocalTensor<half> t2 = tmpBuf2.Get<half>();

        // t1 = 1 + x
        constexpr half ONE = 1.0;
        Adds(t1, xLocal, ONE, len);
        // t2 = 1 - x
        Adds(t2, xLocal, -ONE, len);
        // t1 = ln(1+x), t2 = ln(1-x)
        Ln(t1, t1, len);
        Ln(t2, t2, len);
        // t1 = ln(1+x) - ln(1-x)
        Sub(t1, t1, t2, len);
        // y = 0.5 * t1
        constexpr half HALF = 0.5;
        Muls(yLocal, t1, HALF, len);

        outQueueY.EnQue<half>(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress, uint32_t len)
    {
        LocalTensor<half> yLocal = outQueueY.DeQue<half>();
        DataCopy(yGm[progress * tileLength], yLocal, len);
        outQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    TBuf<TPosition::VECCALC> tmpBuf1;
    TBuf<TPosition::VECCALC> tmpBuf2;

    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;

    uint32_t blockLength = 0; // 本核处理长度
    uint32_t tileLength = 0;  // 每次搬运/计算长度
    uint32_t tileNum = 0;
    uint32_t tailLength = 0;
};

extern "C" __global__ __aicore__ void atanh(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelAtanh op;
    op.Init(x, y, tilingData.totalLength, tilingData.tileLength);
    if (TILING_KEY_IS(1)) {
        op.Process();
    }
}

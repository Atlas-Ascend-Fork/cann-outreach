#include "atanh_tiling.h"
#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;    // double buffer 深度
constexpr uint32_t TILE_LENGTH = 32768; // 每片最大元素数，与 Host 侧一致

class KernelAtanh {
public:
    __aicore__ KernelAtanh() {}

    __aicore__ void Init(GM_ADDR x, GM_ADDR y, uint32_t totalLength, uint32_t tileNum)
    {
        this->blockLength = totalLength;
        this->tileNum = tileNum;
        this->tileLength = (totalLength + tileNum - 1) / tileNum;

        xGm.SetGlobalBuffer((__gm__ half*)x, this->blockLength);
        yGm.SetGlobalBuffer((__gm__ half*)y, this->blockLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileLength * sizeof(half));
        // float32 计算缓冲：x 的提升值与中间/结果值
        pipe.InitBuffer(calcBufX, this->tileLength * sizeof(float));
        pipe.InitBuffer(calcBufY, this->tileLength * sizeof(float));
    }

    __aicore__ void Process()
    {
        for (int32_t i = 0; i < this->tileNum; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ void CopyIn(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        uint32_t len = Min(this->tileLength, this->blockLength - progress * this->tileLength);
        // ND/float16 连续数据，按 8 元素对齐搬运（Block 对齐要求）
        DataCopy(xLocal, xGm[progress * this->tileLength], RoundUp(len, 8) * sizeof(half));
        inQueueX.EnQue(xLocal);
        this->lastLen = len;
    }

    __aicore__ void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();
        LocalTensor<float> xF32 = calcBufX.Get<float>();
        LocalTensor<float> tF32 = calcBufY.Get<float>();

        uint32_t len = this->lastLen;

        // 提升到 float32 计算：atanh(x) = 0.5 * ln((1 + x) / (1 - x))
        Cast(xF32, xLocal, RoundMode::CAST_NONE, len);

        // t = (1 + x) / (1 - x)：先算 1 + x，再原地复用 xF32 存 1 - x
        Adds(tF32, xF32, 1.0f, len);
        Adds(xF32, xF32, -1.0f, len);
        Div(tF32, tF32, xF32, len);
        // ln(num)
        Ln(tF32, tF32, len);
        // 0.5 * ln(...)
        Muls(tF32, tF32, 0.5f, len);

        // float -> half 回落
        Cast(yLocal, tF32, RoundMode::CAST_NONE, len);

        outQueueY.EnQue<half>(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ void CopyOut(int32_t progress)
    {
        LocalTensor<half> yLocal = outQueueY.DeQue<half>();
        uint32_t len = Min(this->tileLength, this->blockLength - progress * this->tileLength);
        DataCopy(yGm[progress * this->tileLength], yLocal, RoundUp(len, 8) * sizeof(half));
        outQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    TBuf<QuePosition::VECCALC> calcBufX;
    TBuf<QuePosition::VECCALC> calcBufY;

    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;

    uint32_t blockLength = 0;
    uint32_t tileLength = 0;
    uint32_t tileNum = 0;
    uint32_t lastLen = 0;
};

extern "C" __global__ __aicore__ void atanh(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    KernelAtanh op;
    // 解析 Host 侧传入的 tiling 数据
    AtanhTilingData tilingData = *reinterpret_cast<AtanhTilingData*>(tiling);
    op.Init(x, y, tilingData.totalLength, tilingData.tileNum);
    op.Process();
}

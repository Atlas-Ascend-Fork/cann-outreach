#include "kernel_operator.h"
#include "../op_host/atanh_tiling.h"

using namespace AscendC;

// 每个 tile 处理的元素个数、双 buffer 深度
constexpr uint32_t TILE_LENGTH = 2048;
constexpr uint32_t BUFFER_NUM  = 2;

class KernelAtanh {
public:
    __aicore__ inline KernelAtanh() {}

    // 4 维张量 [N4,N3,N2,N1] 以 ND 格式拍平成一维处理
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t totalLength)
    {
        // 每个 AI Core 分到的元素数（向上取整），尾部不足的由最后一个 tile 处理
        uint32_t blockLength = (totalLength + GetBlockNum() - 1) / GetBlockNum();
        this->blockLength = blockLength;
        this->tileNum = (blockLength + TILE_LENGTH - 1) / TILE_LENGTH;

        xGm.SetGlobalBuffer((__gm__ half*)x + GetBlockIdx() * blockLength, blockLength);
        yGm.SetGlobalBuffer((__gm__ half*)y + GetBlockIdx() * blockLength, blockLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(calcBuf, 3 * TILE_LENGTH * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        for (int32_t i = 0; i < this->tileNum; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline uint32_t CurCount(int32_t progress)
    {
        uint32_t remain = blockLength - progress * TILE_LENGTH;
        return remain < TILE_LENGTH ? remain : TILE_LENGTH;
    }

    __aicore__ inline void CopyIn(int32_t progress)
    {
        uint32_t count = CurCount(progress);
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        // DataCopyPad 支持任意长度拷贝（处理尾部非对齐）
        DataCopyPad(xLocal, xGm[progress * TILE_LENGTH],
                    DataCopyParams(1, count * sizeof(half), 0, 0));
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        uint32_t count = CurCount(progress);
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();
        LocalTensor<half> num = calcBuf.Get<half>();              // 1 + x
        LocalTensor<half> den = calcBuf.Get<half>()[TILE_LENGTH]; // 1 - x
        LocalTensor<half> t   = calcBuf.Get<half>()[2 * TILE_LENGTH];

        // atanh(x) = 0.5 * ln((1 + x) / (1 - x))，|x| < 1
        Adds(num, xLocal, (half)1.0f, count);
        Subs(den, xLocal, (half)1.0f, count);
        Div(t, num, den, count);
        Ln(t, t, count);
        Muls(yLocal, t, (half)0.5f, count);

        inQueueX.FreeTensor(xLocal);
        outQueueY.EnQue(yLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        uint32_t count = CurCount(progress);
        LocalTensor<half> yLocal = outQueueY.DeQue<half>();
        DataCopyPad(yGm[progress * TILE_LENGTH], yLocal,
                    DataCopyParams(1, count * sizeof(half), 0, 0));
        outQueueY.FreeTensor(yLocal);
    }

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    TBuf<QuePosition::VECCALC> calcBuf;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    uint32_t blockLength;   // 每个 AI Core 处理的元素数
    uint32_t tileNum;       // 每个 AI Core 内循环次数
};

/**
 * atanh 算子核函数：y = atanh(x) = 0.5 * ln((1+x)/(1-x))
 * 输入输出均为 float16(half)，ND 格式，4 维 [N4,N3,N2,N1]
 * tiling 结构由 op_host 的 TilingFunc 填充
 */
extern "C" __global__ __aicore__ void atanh(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(AtanhTilingData, tilingData, tiling);
    KernelAtanh op;
    op.Init(x, y, tilingData.totalLength);
    op.Process();
}

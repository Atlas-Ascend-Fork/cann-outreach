#include "kernel_operator.h"

#include "../op_host/atanh_custom_tiling.h"

using namespace AscendC;

constexpr int32_t TILE_LENGTH = 4096;  // 每个分块的元素数（按 float32 UB 容量计）
constexpr int32_t BUFFER_NUM = 2;      // 输入/输出队列双缓冲

/**
 * atanh(x) = 0.5 * ln((1 + x) / (1 - x)) = 0.5 * (ln(1 + x) - ln(1 - x))
 *
 * float16 精度有限，先上抛到 float32 计算，再下抛回 float16。
 * 定义域 x ∈ (-1, 1)。
 */
class KernelAtanh {
public:
    __aicore__ inline KernelAtanh() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t totalLength)
    {
        this->totalLength = totalLength;

        // 多核切分：核 i 处理 [start, end) 区间
        uint32_t coreNum = GetBlockNum();
        uint32_t coreIdx = GetBlockIdx();
        uint32_t perCore = (totalLength + coreNum - 1) / coreNum;
        this->start = coreIdx * perCore;
        this->end = (this->start + perCore > totalLength) ? totalLength
                                                          : this->start + perCore;

        xGm.SetGlobalBuffer((__gm__ half *)x, totalLength);
        yGm.SetGlobalBuffer((__gm__ half *)y, totalLength);

        pipe.InitBuffer(inQueue, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(outQueue, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        // 中间 float32 缓冲：xF = x 的 fp32；bufA = 1+x；bufB = 1-x
        pipe.InitBuffer(bufX, 1, TILE_LENGTH * sizeof(float));
        pipe.InitBuffer(bufA, 1, TILE_LENGTH * sizeof(float));
        pipe.InitBuffer(bufB, 1, TILE_LENGTH * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        uint32_t offset = start;
        while (offset < end) {
            uint32_t tile = (offset + TILE_LENGTH > end) ? (end - offset)
                                                         : TILE_LENGTH;
            CopyIn(offset, tile);
            Compute(tile);
            CopyOut(offset, tile);
            offset += tile;
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t tile)
    {
        LocalTensor<half> xLocal = inQueue.AllocTensor<half>();
        // 支持尾部非对齐：按实际字节数搬运
        DataCopyParams params{1, static_cast<uint16_t>(tile * sizeof(half)), 0, 0};
        DataCopy(xLocal, xGm[offset], params);
        inQueue.EnQue(xLocal);
    }

    __aicore__ inline void Compute(uint32_t tile)
    {
        LocalTensor<half> xLocal = inQueue.DeQue<half>();
        LocalTensor<float> xF = bufX.Get<float>();
        LocalTensor<float> a = bufA.Get<float>();
        LocalTensor<float> b = bufB.Get<float>();

        // fp16 -> fp32
        Cast(xF, xLocal, RoundMode::CAST_NONE, tile);

        // a = ln(1 + x), b = ln(1 - x)
        Adds(a, xF, 1.0f, tile);
        Subs(b, xF, 1.0f, tile);   // b = x - 1
        Muls(b, b, -1.0f, tile);   // b = 1 - x
        Ln(a, a, tile);
        Ln(b, b, tile);

        // y = 0.5 * (a - b)
        Sub(a, a, b, tile);
        Muls(a, a, 0.5f, tile);

        // fp32 -> fp16
        LocalTensor<half> yLocal = outQueue.AllocTensor<half>();
        Cast(yLocal, a, RoundMode::CAST_RINT, tile);

        outQueue.EnQue<half>(yLocal);
        inQueue.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t tile)
    {
        LocalTensor<half> yLocal = outQueue.DeQue<half>();
        DataCopyParams params{1, static_cast<uint16_t>(tile * sizeof(half)), 0, 0};
        DataCopy(yGm[offset], yLocal, params);
        outQueue.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueue;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueue;
    TBuf<TPosition::VECCALC> bufX;
    TBuf<TPosition::VECCALC> bufA;
    TBuf<TPosition::VECCALC> bufB;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;

    uint32_t totalLength = 0;
    uint32_t start = 0;
    uint32_t end = 0;
};

extern "C" __global__ __aicore__ void atanh_custom(GM_ADDR x, GM_ADDR y,
                                                   GM_ADDR workspace,
                                                   GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);

    KernelAtanh op;
    op.Init(x, y, tilingData.totalLength);
    op.Process();
}

#include "kernel_operator.h"

constexpr uint32_t ELEMS_PER_TILE = 4096; // 每个 tile 处理的元素数（float16）

extern "C" __global__ __aicore__ void atanh(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    using namespace AscendC;

    GET_TILING_DATA(tD, tiling, optiling::TAtanhTilingData);

    uint32_t totalNum = tD.totalNum; // 元素总数
    uint32_t blockIdx = GetBlockIdx();
    uint32_t perCore = tD.tileNum * 16; // 每核处理数（16 = 32B/2B）
    uint32_t lastCoreStart = totalNum - tD.tailNum;

    uint32_t offset = blockIdx * perCore;
    uint32_t calcNum = 0;
    if (offset < lastCoreStart) {
        calcNum = (offset + perCore <= totalNum) ? perCore : totalNum - offset;
    }
    if (calcNum == 0) {
        return;
    }

    // 按 16 元素（32B）对齐的拷贝长度
    uint32_t alignedNum = (calcNum + 15) / 16 * 16;

    GlobalTensor<half> xGm, yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x), totalNum);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y), totalNum);

    TPipe pipe;
    TBuf<TPosition::VECCALC> xBuf, tmpBuf;
    pipe.InitBuffer(xBuf, alignedNum * sizeof(half));
    pipe.InitBuffer(tmpBuf, alignedNum * sizeof(float));

    LocalTensor<half> xLocal = xBuf.Get<half>();
    LocalTensor<half> yLocal = xBuf.Get<half>(alignedNum / 2); // 复用 buffer 前半
    LocalTensor<float> xFloat = tmpBuf.Get<float>();

    // 拷入
    DataCopy(xLocal, xGm[offset], alignedNum);
    MTE2Wait();

    // half -> float
    LocalTensor<float> calcBuf = xLocal.ReinterpretCast<float>();
    // 使用独立 float 计算缓冲：先将 half 拷到对齐区域再转
    Cast(xFloat, xLocal, RoundMode::CAST_NONE, alignedNum);
    PipeBarrier<PIPE_V>();

    // atanh(x) = 0.5 * ln((1 + x) / (1 - x))
    LocalTensor<float> numerator = xFloat;           // 1 + x
    LocalTensor<float> denominator = xFloat;         // 复用，见下
    // 分子: 1 + x
    Adds(numerator, xFloat, 1.0f, alignedNum);
    PipeBarrier<PIPE_V>();
    // 分母: 1 - x = -(x - 1)
    Muls(denominator, xFloat, -1.0f, alignedNum);
    PipeBarrier<PIPE_V>();
    Adds(denominator, denominator, 1.0f, alignedNum);
    PipeBarrier<PIPE_V>();
    // (1 + x) / (1 - x)
    Div(numerator, numerator, denominator, alignedNum);
    PipeBarrier<PIPE_V>();
    // ln((1 + x) / (1 - x))
    Ln(numerator, numerator, alignedNum);
    PipeBarrier<PIPE_V>();
    // 0.5 * ln(...)
    Muls(numerator, numerator, 0.5f, alignedNum);
    PipeBarrier<PIPE_V>();

    // float -> half
    Cast(yLocal, numerator, RoundMode::CAST_RINT, alignedNum);
    PipeBarrier<PIPE_V>();

    // 拷出
    MTE3Wait();
    DataCopy(yGm[offset], yLocal, alignedNum);
    MTE3WaitAll();
}

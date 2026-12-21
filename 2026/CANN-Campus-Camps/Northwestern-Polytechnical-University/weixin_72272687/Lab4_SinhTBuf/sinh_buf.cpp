#include "kernel_operator.h"
using namespace AscendC;

// 固定使用 8 个核，各核负责一段连续的 float 数据。
constexpr int TILE = 2048;
constexpr int STEPS = 1;
constexpr int BYTES = TILE * sizeof(float);

extern "C" __global__ __aicore__ void sinh_buf(GM_ADDR x, GM_ADDR y) {
#ifdef NATIVE_A2
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#endif
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> in;
    TQue<QuePosition::VECOUT, 1> out;
    pipe.InitBuffer(in, 1, BYTES);
    pipe.InitBuffer(out, 1, BYTES);
    TBuf<QuePosition::VECCALC> tmp;
    pipe.InitBuffer(tmp, BYTES);
    auto neg = tmp.Get<float>();
    const int start = GetBlockIdx() * STEPS * TILE;
    GlobalTensor<float> gx, gy;
    gx.SetGlobalBuffer((__gm__ float*)x + start, STEPS * TILE);
    gy.SetGlobalBuffer((__gm__ float*)y + start, STEPS * TILE);

    for (int j = 0; j < STEPS; ++j) {
        int offset = j * TILE;
        auto src = in.AllocTensor<float>();
        DataCopy(src, gx[offset], TILE);
        in.EnQue(src);
        auto u = in.DeQue<float>();
        auto v = out.AllocTensor<float>();
        // sinh(x) = (exp(x) - exp(-x)) / 2
        Exp(v, u, TILE);
        PipeBarrier<PIPE_V>();
        Muls(neg, u, -1.0f, TILE);
        PipeBarrier<PIPE_V>();
        Exp(neg, neg, TILE);
        PipeBarrier<PIPE_V>();
        Sub(v, v, neg, TILE);
        PipeBarrier<PIPE_V>();
        Muls(v, v, 0.5f, TILE);
        out.EnQue(v);
        in.FreeTensor(u);
        auto result = out.DeQue<float>();
        DataCopy(gy[offset], result, TILE);
        out.FreeTensor(result);
    }
}

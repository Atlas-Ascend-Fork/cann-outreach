#include "kernel_operator.h"
using namespace AscendC;

// 固定使用 8 个核，各核负责一段连续的 float 数据。
constexpr int TILE = 2048;
constexpr int STEPS = 100;
constexpr int BYTES = TILE * sizeof(float);

extern "C" __global__ __aicore__ void leaky_relu_custom(GM_ADDR x, GM_ADDR a, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> in;
    TQue<QuePosition::VECOUT, 1> out;
    pipe.InitBuffer(in, 1, BYTES);
    pipe.InitBuffer(out, 1, BYTES);
    const int start = GetBlockIdx() * STEPS * TILE;
    GlobalTensor<float> gx, gy, ga;
    gx.SetGlobalBuffer((__gm__ float*)x + start, STEPS * TILE);
    gy.SetGlobalBuffer((__gm__ float*)y + start, STEPS * TILE);
    ga.SetGlobalBuffer((__gm__ float*)a, 1);
    const float slope = ga.GetValue(0);

    for (int j = 0; j < STEPS; ++j) {
        int offset = j * TILE;
        auto src = in.AllocTensor<float>();
        DataCopy(src, gx[offset], TILE);
        in.EnQue(src);
        auto u = in.DeQue<float>();
        auto v = out.AllocTensor<float>();
        LeakyRelu(v, u, slope, TILE);
        out.EnQue(v);
        in.FreeTensor(u);
        auto result = out.DeQue<float>();
        DataCopy(gy[offset], result, TILE);
        out.FreeTensor(result);
    }
}

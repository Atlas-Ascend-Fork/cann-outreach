#include "kernel_operator.h"
using namespace AscendC;

// 固定使用 8 个核，各核负责一段连续的 float 数据。
constexpr int TILE = 2048;
constexpr int STEPS = 1;
constexpr int BYTES = TILE * sizeof(float);

extern "C" __global__ __aicore__ void add_relu(GM_ADDR x, GM_ADDR b, GM_ADDR y) {
#ifdef NATIVE_A2
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#endif
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> in, other;
    TQue<QuePosition::VECOUT, 1> out;
    pipe.InitBuffer(in, 1, BYTES);
    pipe.InitBuffer(out, 1, BYTES);
    pipe.InitBuffer(other, 1, BYTES);
    const int start = GetBlockIdx() * STEPS * TILE;
    GlobalTensor<float> gx, gy, gb;
    gx.SetGlobalBuffer((__gm__ float*)x + start, STEPS * TILE);
    gy.SetGlobalBuffer((__gm__ float*)y + start, STEPS * TILE);
    gb.SetGlobalBuffer((__gm__ float*)b + start, TILE);

    for (int j = 0; j < STEPS; ++j) {
        int offset = j * TILE;
        auto src = in.AllocTensor<float>();
        DataCopy(src, gx[offset], TILE);
        in.EnQue(src);
        auto second = other.AllocTensor<float>();
        DataCopy(second, gb[offset], TILE);
        other.EnQue(second);
        auto rhs = other.DeQue<float>();
        auto u = in.DeQue<float>();
        auto v = out.AllocTensor<float>();
        AddRelu(v, u, rhs, TILE);
        other.FreeTensor(rhs);
        out.EnQue(v);
        in.FreeTensor(u);
        auto result = out.DeQue<float>();
        DataCopy(gy[offset], result, TILE);
        out.FreeTensor(result);
    }
}

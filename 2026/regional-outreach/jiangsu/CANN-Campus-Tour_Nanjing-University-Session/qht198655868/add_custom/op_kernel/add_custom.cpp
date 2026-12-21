#include "kernel_operator.h"
using namespace AscendC;

constexpr uint32_t TILE = 8192;
constexpr int32_t DEPTH = 2;

class KernelAddCustom {
    TPipe pipe;
    TQue<QuePosition::VECIN, DEPTH> qx, qy;
    TQue<QuePosition::VECOUT, DEPTH> qz;
    GlobalTensor<half> x, y, z;
public:
    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t n)
    {
        x.SetGlobalBuffer((__gm__ half *)a, n);
        y.SetGlobalBuffer((__gm__ half *)b, n);
        z.SetGlobalBuffer((__gm__ half *)c, n);
        pipe.InitBuffer(qx, DEPTH, TILE * sizeof(half));
        pipe.InitBuffer(qy, DEPTH, TILE * sizeof(half));
        pipe.InitBuffer(qz, DEPTH, TILE * sizeof(half));
    }

    __aicore__ inline void Process(uint32_t n)
    {
        for (uint32_t offset = 0; offset < n;) {
            const uint32_t count = n - offset < TILE ? n - offset : TILE;
            // 搬运长度按字节指定，末块仅访问有效范围。
            DataCopyExtParams span{1, static_cast<uint32_t>(count * sizeof(half)), 0, 0, 0};
            DataCopyPadExtParams<half> pad{false, 0, 0, 0};
            auto a = qx.AllocTensor<half>();
            auto b = qy.AllocTensor<half>();
            DataCopyPad(a, x[offset], span, pad);
            DataCopyPad(b, y[offset], span, pad);
            qx.EnQue(a);
            qy.EnQue(b);

            auto lhs = qx.DeQue<half>();
            auto rhs = qy.DeQue<half>();
            auto sum = qz.AllocTensor<half>();
            Add(sum, lhs, rhs, count);
            qz.EnQue(sum);
            qx.FreeTensor(lhs);
            qy.FreeTensor(rhs);

            auto out = qz.DeQue<half>();
            DataCopyPad(z[offset], out, span);
            qz.FreeTensor(out);
            offset += count;
        }
    }
};

extern "C" __global__ __aicore__ void add_custom(
    GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(data, tiling);
    KernelAddCustom op;
    op.Init(x, y, z, data.totalLength);
    op.Process(data.totalLength);
}

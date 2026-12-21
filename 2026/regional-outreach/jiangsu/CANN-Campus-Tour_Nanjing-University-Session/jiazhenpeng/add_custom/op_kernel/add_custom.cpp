#include "kernel_operator.h"

using namespace AscendC;

class KernelAddCustom {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t total, uint32_t tile)
    {
        total_ = total;
        tile_ = tile;
        x_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x), total);
        y_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y), total);
        z_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(z), total);
        pipe_.InitBuffer(qx_, 2, tile * sizeof(half));
        pipe_.InitBuffer(qy_, 2, tile * sizeof(half));
        pipe_.InitBuffer(qz_, 2, tile * sizeof(half));
    }

    __aicore__ inline void CopyIn(uint32_t start, uint32_t n)
    {
        DataCopyExtParams span{1, static_cast<uint32_t>(n * sizeof(half)), 0, 0, 0};
        DataCopyPadExtParams<half> pad{false, 0, 0, 0};
        auto lx = qx_.AllocTensor<half>();
        auto ly = qy_.AllocTensor<half>();
        DataCopyPad(lx, x_[start], span, pad);
        DataCopyPad(ly, y_[start], span, pad);
        qx_.EnQue(lx);
        qy_.EnQue(ly);
    }

    __aicore__ inline void Compute(uint32_t n)
    {
        auto a = qx_.DeQue<half>();
        auto b = qy_.DeQue<half>();
        auto c = qz_.AllocTensor<half>();
        Add(c, a, b, static_cast<int32_t>(n));
        qz_.EnQue(c);
        qx_.FreeTensor(a);
        qy_.FreeTensor(b);
    }

    __aicore__ inline void CopyOut(uint32_t start, uint32_t n)
    {
        DataCopyExtParams span{1, static_cast<uint32_t>(n * sizeof(half)), 0, 0, 0};
        auto out = qz_.DeQue<half>();
        DataCopyPad(z_[start], out, span);
        qz_.FreeTensor(out);
    }

    __aicore__ inline void Process()
    {
        // Each core owns whole tiles. Only the final tile may be short.
        const uint32_t tiles = 1 + (total_ - 1) / tile_;
        for (uint32_t t = GetBlockIdx(); t < tiles; t += GetBlockNum()) {
            const uint32_t start = t * tile_;
            const uint32_t left = total_ - start;
            const uint32_t n = left < tile_ ? left : tile_;
            CopyIn(start, n);
            Compute(n);
            CopyOut(start, n);
        }
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, 2> qx_, qy_;
    TQue<QuePosition::VECOUT, 2> qz_;
    GlobalTensor<half> x_, y_, z_;
    uint32_t total_, tile_;
};

extern "C" __global__ __aicore__ void add_custom(
    GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(data, tiling);
    KernelAddCustom kernel;
    kernel.Init(x, y, z, data.total, data.tileSize);
    kernel.Process();
}
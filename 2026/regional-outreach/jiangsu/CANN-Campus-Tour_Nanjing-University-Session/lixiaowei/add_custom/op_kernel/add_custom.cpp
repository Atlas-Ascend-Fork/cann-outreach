#include "kernel_operator.h"

using namespace AscendC;
namespace {
constexpr uint32_t kTile = 2048;

class VectorAdd {
public:
    __aicore__ inline void Run(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint64_t elements) {
        xGm.SetGlobalBuffer((__gm__ half *)x, elements);
        yGm.SetGlobalBuffer((__gm__ half *)y, elements);
        zGm.SetGlobalBuffer((__gm__ half *)z, elements);
        pipe.InitBuffer(xQueue, 1, kTile * sizeof(half));
        pipe.InitBuffer(yQueue, 1, kTile * sizeof(half));
        pipe.InitBuffer(zQueue, 1, kTile * sizeof(half));
        for (uint64_t offset = 0; offset < elements; offset += kTile) {
            uint64_t remaining = elements - offset;
            uint32_t count = remaining < kTile ? static_cast<uint32_t>(remaining) : kTile;
            DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(half)), 0, 0, 0};
            DataCopyPadExtParams<half> pad{false, 0, 0, 0};
            auto a = xQueue.AllocTensor<half>();
            auto b = yQueue.AllocTensor<half>();
            DataCopyPad(a, xGm[offset], copy, pad);
            DataCopyPad(b, yGm[offset], copy, pad);
            xQueue.EnQue(a);
            yQueue.EnQue(b);

            a = xQueue.DeQue<half>();
            b = yQueue.DeQue<half>();
            auto c = zQueue.AllocTensor<half>();
            Add(c, a, b, count);
            zQueue.EnQue(c);
            xQueue.FreeTensor(a);
            yQueue.FreeTensor(b);

            c = zQueue.DeQue<half>();
            DataCopyPad(zGm[offset], c, copy);
            zQueue.FreeTensor(c);
        }
    }
private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> xQueue, yQueue;
    TQue<QuePosition::VECOUT, 1> zQueue;
    GlobalTensor<half> xGm, yGm, zGm;
};
}

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                  GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(data, tiling);
    VectorAdd op;
    op.Run(x, y, z, data.elements);
}

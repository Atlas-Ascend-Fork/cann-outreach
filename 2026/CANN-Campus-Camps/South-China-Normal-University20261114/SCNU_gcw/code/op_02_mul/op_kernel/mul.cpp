// Kernel侧核函数实现
#include "kernel_operator.h"

#include "mul_tiling.h"
#include "tiling_key_mul.h"

namespace {
constexpr int64_t Tile = 128;

template <class T>
class KernelMul {
public:
    __aicore__ inline void Execute(GM_ADDR x, GM_ADDR y, GM_ADDR z, int64_t length) {
        if (length <= 0) {
            return;
        }
        const int64_t cores = static_cast<int64_t>(AscendC::GetBlockNum());
        const int64_t block = static_cast<int64_t>(AscendC::GetBlockIdx());
        const int64_t tileNum = (length + Tile - 1) / Tile;  // ceil 语义，覆盖尾块
        const int64_t begin = tileNum * block / cores;
        const int64_t end = tileNum * (block + 1) / cores;
        if (begin >= end) {
            return;
        }
        const int64_t beginOffset = begin * Tile;
        const int64_t endOffset = (end * Tile < length) ? (end * Tile) : length;
        const int64_t coreLength = endOffset - beginOffset;

        AscendC::GlobalTensor<T> gx, gy, gz;
        gx.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + beginOffset, coreLength);
        gy.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + beginOffset, coreLength);
        gz.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(z) + beginOffset, coreLength);
        pipe.InitBuffer(qx, 2, Tile * sizeof(T));
        pipe.InitBuffer(qy, 2, Tile * sizeof(T));
        pipe.InitBuffer(qz, 2, Tile * sizeof(T));

        AscendC::DataCopyPadExtParams<T> padParams;
        padParams.isPad = true;
        padParams.leftPadding = 0;
        padParams.rightPadding = 0;
        padParams.paddingValue = static_cast<T>(0);

        for (int64_t i = 0; i < end - begin; ++i) {
            const int64_t tileOffset = i * Tile;
            const int64_t remain = length - beginOffset - tileOffset;
            const int64_t count = (remain < Tile) ? remain : Tile;
            const uint32_t bytes = static_cast<uint32_t>(count * sizeof(T));

            AscendC::DataCopyExtParams copyInParams{1, bytes, 0, 0, 0};
            auto a = qx.AllocTensor<T>();
            auto b = qy.AllocTensor<T>();
            AscendC::DataCopyPad(a, gx[tileOffset], copyInParams, padParams);
            AscendC::DataCopyPad(b, gy[tileOffset], copyInParams, padParams);
            qx.EnQue(a);
            qy.EnQue(b);
            a = qx.DeQue<T>();
            b = qy.DeQue<T>();
            auto c = qz.AllocTensor<T>();
            AscendC::Mul(c, a, b, static_cast<uint32_t>(count));
            qz.EnQue(c);
            qx.FreeTensor(a);
            qy.FreeTensor(b);
            c = qz.DeQue<T>();
            AscendC::DataCopyExtParams copyOutParams{1, bytes, 0, 0, 0};
            AscendC::DataCopyPad(gz[tileOffset], c, copyOutParams);
            qz.FreeTensor(c);
        }
    }
private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> qx, qy;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> qz;
};
}

template <typename DT_X>
 __global__ __aicore__ void mul(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(MulTilingData);
    GET_TILING_DATA_WITH_STRUCT(MulTilingData, tiling_data, tiling);
    KernelMul<DT_X> op;
    op.Execute(x, y, z, tiling_data.length);
}

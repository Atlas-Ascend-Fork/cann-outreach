// Gcd123 自定义算子：求最大公约数
// 2 输入（self、other，float16，4D ND，满足 broadcast 关系）
// 1 输出（out，float16，shape = self 与 other broadcast 后的 shape）
#include "kernel_operator.h"
#include "gcd123_tiling.h"

using namespace AscendC;

constexpr uint32_t TILE_LENGTH = 512; // 每个 Block 每轮处理的输出元素个数

class KernelGcd123 {
public:
    __aicore__ inline KernelGcd123() {}

    __aicore__ inline void Init(GM_ADDR self, GM_ADDR other, GM_ADDR out,
        const Gcd123TilingData &tiling)
    {
        uint32_t blockIdx = GetBlockIdx();
        uint32_t blockNum = GetBlockNum();
        uint64_t perBlock = tiling.totalOut / blockNum;

        // 将输出按 block 均匀切分，尾块归最后一个 block
        this->startIdx = blockIdx * perBlock;
        this->endIdx = (blockIdx == blockNum - 1) ? tiling.totalOut : startIdx + perBlock;

        for (int32_t d = 0; d < 4; d++) {
            this->outShape[d] = tiling.outShape[d];
            this->selfShape[d] = tiling.selfShape[d];
            this->otherShape[d] = tiling.otherShape[d];
        }

        selfGm.SetGlobalBuffer((__gm__ half *)self);
        otherGm.SetGlobalBuffer((__gm__ half *)other);
        outGm.SetGlobalBuffer((__gm__ half *)out);
    }

    __aicore__ inline void Process()
    {
        uint64_t tileNum = (endIdx - startIdx + TILE_LENGTH - 1) / TILE_LENGTH;
        for (uint64_t i = 0; i < tileNum; i++) {
            ComputeTile(i);
        }
    }

private:
    // 输出元素的一维下标 -> 输入元素的一维下标（按维 broadcast：输入该维为 1 时复用 0）
    __aicore__ inline uint64_t BroadcastIdx(uint64_t outIdx, const uint32_t inShape[4])
    {
        // 先逐维分解出输出坐标（d=3 为最内层）
        uint32_t coord[4];
        uint64_t remain = outIdx;
        for (int32_t d = 3; d >= 0; d--) {
            coord[d] = (uint32_t)(remain % outShape[d]);
            remain /= outShape[d];
        }
        // 再按从外到内的顺序重建输入一维下标
        uint64_t inIdx = 0;
        for (int32_t d = 0; d < 4; d++) {
            uint32_t dim = inShape[d];
            inIdx = inIdx * dim + ((dim == 1) ? 0 : coord[d]);
        }
        return inIdx;
    }

    // 欧几里得算法求最大公约数（float16 语义按整数处理）
    __aicore__ inline int32_t GcdInt(int32_t a, int32_t b)
    {
        if (a < 0) a = -a;
        if (b < 0) b = -b;
        while (b != 0) {
            int32_t t = a % b;
            a = b;
            b = t;
        }
        return a;
    }

    __aicore__ inline void ComputeTile(uint64_t tileId)
    {
        uint64_t tileStart = startIdx + tileId * TILE_LENGTH;
        uint64_t tileEnd = (endIdx - tileStart > TILE_LENGTH) ? tileStart + TILE_LENGTH : endIdx;

        for (uint64_t outIdx = tileStart; outIdx < tileEnd; outIdx++) {
            int32_t a = (int32_t)(float)selfGm.GetValue(BroadcastIdx(outIdx, selfShape));
            int32_t b = (int32_t)(float)otherGm.GetValue(BroadcastIdx(outIdx, otherShape));
            int32_t g = GcdInt(a, b);
            outGm.SetValue(outIdx, (half)(float)g);
        }
    }

private:
    GlobalTensor<half> selfGm;
    GlobalTensor<half> otherGm;
    GlobalTensor<half> outGm;
    uint64_t startIdx;
    uint64_t endIdx;
    uint32_t outShape[4];
    uint32_t selfShape[4];
    uint32_t otherShape[4];
};

extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    REGISTER_TILING_DEFAULT(Gcd123TilingData);
    GET_TILING_DATA_WITH_STRUCT(Gcd123TilingData, tilingData, tiling);

    KernelGcd123 op;
    op.Init(self, other, out, tilingData);
    op.Process();
}

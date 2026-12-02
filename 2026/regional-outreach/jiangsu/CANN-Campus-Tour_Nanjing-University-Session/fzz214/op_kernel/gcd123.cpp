#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

#include "../op_host/gcd123_tiling.h"

using namespace AscendC;

namespace {
constexpr size_t kRank = 4; // 与 tiling 侧保持一致的 4 维 shape
} // namespace

class KernelGcd123 {
public:
    __aicore__ KernelGcd123() {}

    __aicore__ void Init(GM_ADDR selfGmAddr, GM_ADDR otherGmAddr, GM_ADDR outGmAddr,
        const optiling::TilingDataForGcd123* tiling)
    {
        selfGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(selfGmAddr));
        otherGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(otherGmAddr));
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(outGmAddr));

        totalNum = tiling->totalNum;
        dims[0] = tiling->outDim0;
        dims[1] = tiling->outDim1;
        dims[2] = tiling->outDim2;
        dims[3] = tiling->outDim3;
        selfStride[0] = tiling->selfStride0;
        selfStride[1] = tiling->selfStride1;
        selfStride[2] = tiling->selfStride2;
        selfStride[3] = tiling->selfStride3;
        otherStride[0] = tiling->otherStride0;
        otherStride[1] = tiling->otherStride1;
        otherStride[2] = tiling->otherStride2;
        otherStride[3] = tiling->otherStride3;

        // 预计算各维步长乘积，用于输出一维下标 -> 4 维坐标分解
        dimProd[3] = 1;
        for (int i = 2; i >= 0; --i) {
            dimProd[i] = dimProd[i + 1] * dims[i + 1];
        }

        // 按 core 均分输出元素
        uint64_t blockNum = static_cast<uint64_t>(GetBlockNum());
        uint64_t blockIdx = static_cast<uint64_t>(GetBlockIdx());
        uint64_t elemsPerBlock = (totalNum + blockNum - 1) / blockNum;
        startIdx = blockIdx * elemsPerBlock;
        endIdx = startIdx + elemsPerBlock;
        if (endIdx > totalNum) {
            endIdx = totalNum;
        }
    }

    __aicore__ void Process()
    {
        for (uint64_t i = startIdx; i < endIdx; ++i) {
            outGm.SetValue(i, ComputeOne(i));
        }
    }

private:
    // 输出一维下标 -> 4 维坐标 -> 输入一维下标（广播维度步长为 0）
    __aicore__ uint64_t InputIndex(const uint64_t* stride, uint64_t outIdx) const
    {
        uint64_t idx = 0;
        uint64_t rem = outIdx;
        for (size_t d = 0; d < kRank; ++d) {
            uint64_t coord = rem / dimProd[d];
            rem %= dimProd[d];
            idx += coord * stride[d];
        }
        return idx;
    }

    // 欧几里得算法求最大公约数（入参均为非负数）
    __aicore__ int32_t GcdInt(int32_t a, int32_t b) const
    {
        while (b != 0) {
            int32_t t = a % b;
            a = b;
            b = t;
        }
        return a;
    }

    __aicore__ half ComputeOne(uint64_t outIdx)
    {
        uint64_t selfIdx = InputIndex(selfStride, outIdx);
        uint64_t otherIdx = InputIndex(otherStride, outIdx);

        float fa = static_cast<float>(selfGm.GetValue(selfIdx));
        float fb = static_cast<float>(otherGm.GetValue(otherIdx));
        int32_t a = static_cast<int32_t>(fa < 0 ? -fa : fa);
        int32_t b = static_cast<int32_t>(fb < 0 ? -fb : fb);

        // gcd(0, x) = |x|, gcd(0, 0) = 0
        int32_t result = (a == 0) ? b : GcdInt(a, b);
        return static_cast<half>(result);
    }

    GlobalTensor<half> selfGm;
    GlobalTensor<half> otherGm;
    GlobalTensor<half> outGm;

    uint64_t totalNum = 0;
    uint64_t dims[kRank] = {1, 1, 1, 1};
    uint64_t selfStride[kRank] = {0, 0, 0, 0};
    uint64_t otherStride[kRank] = {0, 0, 0, 0};
    uint64_t dimProd[kRank] = {1, 1, 1, 1};
    uint64_t startIdx = 0;
    uint64_t endIdx = 0;
};

// 算子入口：2 输入（self、other）、1 输出（out），float16 / ND
extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelGcd123 op;
    op.Init(self, other, out, &tilingData);
    op.Process();
}

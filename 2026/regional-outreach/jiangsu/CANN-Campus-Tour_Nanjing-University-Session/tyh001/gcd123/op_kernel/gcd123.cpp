#include "kernel_operator.h"

using namespace AscendC;
#include "../op_host/gcd123_tiling.h"

constexpr uint32_t BUFFER_NUM = 2; // double buffer

// Kernel: gcd123 —— 对 self/other broadcast 后逐元素求最大公约数
// 数据类型 float16, 格式 ND, 4 维 Shape [N4, N3, N2, N1]
class KernelGcd123 {
public:
    __aicore__ inline KernelGcd123() {}

    __aicore__ inline void Init(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                optiling::Gcd123TilingData& tiling)
    {
        totalElements = tiling.totalElements;
        tileLength = tiling.tileLength;

        selfShape[0] = tiling.selfShape0;
        selfShape[1] = tiling.selfShape1;
        selfShape[2] = tiling.selfShape2;
        selfShape[3] = tiling.selfShape3;
        otherShape[0] = tiling.otherShape0;
        otherShape[1] = tiling.otherShape1;
        otherShape[2] = tiling.otherShape2;
        otherShape[3] = tiling.otherShape3;
        outShape[0] = tiling.outShape0;
        outShape[1] = tiling.outShape1;
        outShape[2] = tiling.outShape2;
        outShape[3] = tiling.outShape3;

        selfGM.SetGlobalBuffer((__gm__ half*)self);
        otherGM.SetGlobalBuffer((__gm__ half*)other);
        outGM.SetGlobalBuffer((__gm__ half*)out);

        // 计算各维 stride（out/self/other 均为 4 维 ND 布局）
        outStride0 = outShape[1] * outShape[2] * outShape[3];
        outStride1 = outShape[2] * outShape[3];
        outStride2 = outShape[3];
        selfStride0 = selfShape[1] * selfShape[2] * selfShape[3];
        selfStride1 = selfShape[2] * selfShape[3];
        selfStride2 = selfShape[3];
        otherStride0 = otherShape[1] * otherShape[2] * otherShape[3];
        otherStride1 = otherShape[2] * otherShape[3];
        otherStride2 = otherShape[3];
    }

    __aicore__ inline void Process()
    {
        uint32_t blockId = GetBlockIdx();
        uint32_t blockNum = GetBlockNum();

        // 各核分段处理输出元素
        uint64_t perBlock = (totalElements + blockNum - 1) / blockNum;
        uint64_t start = blockId * perBlock;
        uint64_t end = start + perBlock;
        if (end > totalElements) {
            end = totalElements;
        }
        if (start >= end) {
            return;
        }

        for (uint64_t idx = start; idx < end; ++idx) {
            uint32_t selfOffset = 0;
            uint32_t otherOffset = 0;

            // 由输出一维下标反推 4 维下标，再做 broadcast 映射
            uint64_t rem = idx;
            uint32_t o0 = static_cast<uint32_t>(rem / outStride0); rem = rem % outStride0;
            uint32_t o1 = static_cast<uint32_t>(rem / outStride1); rem = rem % outStride1;
            uint32_t o2 = static_cast<uint32_t>(rem / outStride2);
            uint32_t o3 = static_cast<uint32_t>(rem % outStride2);

            selfOffset += (selfShape[0] == 1 ? 0 : o0 * selfStride0)
                        + (selfShape[1] == 1 ? 0 : o1 * selfStride1)
                        + (selfShape[2] == 1 ? 0 : o2 * selfStride2)
                        + (selfShape[3] == 1 ? 0 : o3);
            otherOffset += (otherShape[0] == 1 ? 0 : o0 * otherStride0)
                         + (otherShape[1] == 1 ? 0 : o1 * otherStride1)
                         + (otherShape[2] == 1 ? 0 : o2 * otherStride2)
                         + (otherShape[3] == 1 ? 0 : o3);

            float a = static_cast<float>(selfGM.GetValue(selfOffset));
            float b = static_cast<float>(otherGM.GetValue(otherOffset));
            float g = GcdScalar(a, b);

            outGM.SetValue(static_cast<uint64_t>(idx), static_cast<half>(g));
        }
    }

private:
    // 标量欧几里得算法: 假定输入为 float16 可精确表示的非负整数值
    __aicore__ inline float GcdScalar(float a, float b)
    {
        if (a < 0) a = -a;
        if (b < 0) b = -b;
        if (a == 0) return b;
        if (b == 0) return a;
        while (b > 0.5f) { // b 为有效整数余数
            float r = a - b * static_cast<float>(static_cast<int32_t>(a / b));
            a = b;
            b = r;
        }
        return a;
    }

private:
    GlobalTensor<half> selfGM;
    GlobalTensor<half> otherGM;
    GlobalTensor<half> outGM;

    uint32_t totalElements = 0;
    uint32_t tileLength = 0;

    uint32_t selfShape[4] = {1, 1, 1, 1};
    uint32_t otherShape[4] = {1, 1, 1, 1};
    uint32_t outShape[4] = {1, 1, 1, 1};

    uint32_t outStride0 = 1, outStride1 = 1, outStride2 = 1;
    uint32_t selfStride0 = 1, selfStride1 = 1, selfStride2 = 1;
    uint32_t otherStride0 = 1, otherStride1 = 1, otherStride2 = 1;
};

extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelGcd123 op;
    op.Init(self, other, out, tilingData);
    op.Process();
}

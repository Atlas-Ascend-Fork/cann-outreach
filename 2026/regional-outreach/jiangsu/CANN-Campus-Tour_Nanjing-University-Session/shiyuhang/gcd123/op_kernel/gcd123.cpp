/**
 * @file gcd123.cpp
 * @brief gcd123 算子 Kernel 侧实现：对 Broadcast 后的每个元素用
 *        欧几里得算法求最大公约数（float16 承载整数值）。
 *
 * 数据流：self / other 直接从 GlobalMemory 逐元素读取，
 *        按 outDim 做 Broadcast 索引映射后在标量域计算 GCD，
 *        结果写回 out 的 GlobalMemory。
 */
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "gcd123_tiling.h"

using namespace AscendC;

namespace {

constexpr int32_t DIM_NUM = 4;

class KernelGcd123 {
public:
    __aicore__ inline KernelGcd123() {}

    __aicore__ inline void Init(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                const optiling::Gcd123TilingData &tilingData)
    {
        selfGm.SetGlobalBuffer(reinterpret_cast<__fp16 *>(self));
        otherGm.SetGlobalBuffer(reinterpret_cast<__fp16 *>(other));
        outGm.SetGlobalBuffer(reinterpret_cast<__fp16 *>(out));

        totalNum = tilingData.get_totalNum();
        for (int32_t i = 0; i < DIM_NUM; ++i) {
            selfDim[i] = tilingData.get_selfDim(i);
            otherDim[i] = tilingData.get_otherDim(i);
            outDim[i] = tilingData.get_outDim(i);
        }

        // 按核均匀切分输出元素
        uint32_t blockIdx = GetBlockIdx();
        uint32_t blockNum = GetBlockNum();
        uint32_t blockLen = (totalNum + blockNum - 1) / blockNum;
        startIdx = blockIdx * blockLen;
        endIdx = (startIdx + blockLen) < totalNum ? (startIdx + blockLen) : totalNum;
    }

    __aicore__ inline void Process()
    {
        for (uint32_t i = startIdx; i < endIdx; ++i) {
            uint32_t idx[DIM_NUM];
            Decompose(i, idx);
            __fp16 a = selfGm.GetValue(MapOffset(selfDim, idx));
            __fp16 b = otherGm.GetValue(MapOffset(otherDim, idx));
            outGm.SetValue(i, GcdHalf(a, b));
        }
    }

private:
    /**
     * 将输出平坦索引分解为 4 维坐标 [n4, n3, n2, n1]。
     */
    __aicore__ inline void Decompose(uint32_t flat, uint32_t (&idx)[DIM_NUM]) const
    {
        idx[3] = flat % outDim[3];
        uint32_t t = flat / outDim[3];
        idx[2] = t % outDim[2];
        t = t / outDim[2];
        idx[1] = t % outDim[1];
        idx[0] = t / outDim[1];
    }

    /**
     * Broadcast 索引映射：该维大小为 1 时坐标固定为 0，否则取输出坐标。
     */
    __aicore__ inline uint32_t MapOffset(const uint32_t (&dims)[DIM_NUM],
                                         const uint32_t (&idx)[DIM_NUM]) const
    {
        return (dims[0] == 1U ? 0U : idx[0]) * dims[1] * dims[2] * dims[3] +
               (dims[1] == 1U ? 0U : idx[1]) * dims[2] * dims[3] +
               (dims[2] == 1U ? 0U : idx[2]) * dims[3] +
               (dims[3] == 1U ? 0U : idx[3]);
    }

    /**
     * float16 承载的整数值求最大公约数（欧几里得算法）。
     */
    __aicore__ inline __fp16 GcdHalf(__fp16 a, __fp16 b) const
    {
        int32_t x = static_cast<int32_t>(static_cast<float>(a));
        int32_t y = static_cast<int32_t>(static_cast<float>(b));
        if (x < 0) {
            x = -x;
        }
        if (y < 0) {
            y = -y;
        }
        while (y != 0) {
            int32_t r = x % y;
            x = y;
            y = r;
        }
        return static_cast<__fp16>(static_cast<float>(x));
    }

    GlobalTensor<__fp16> selfGm;
    GlobalTensor<__fp16> otherGm;
    GlobalTensor<__fp16> outGm;

    uint32_t totalNum = 0;
    uint32_t selfDim[DIM_NUM] = {1, 1, 1, 1};
    uint32_t otherDim[DIM_NUM] = {1, 1, 1, 1};
    uint32_t outDim[DIM_NUM] = {1, 1, 1, 1};
    uint32_t startIdx = 0;
    uint32_t endIdx = 0;
};

}  // namespace

extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                             GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelGcd123 kernel;
    kernel.Init(self, other, out, tilingData);
    kernel.Process();
}

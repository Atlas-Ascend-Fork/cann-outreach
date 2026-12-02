#include "kernel_operator.h"

#include "gcd123_tiling.h"

namespace {

constexpr uint32_t DIM_NUM = 4;

// 欧几里得法求最大公约数（输入为绝对值，非负）
__aicore__ inline uint32_t ComputeGcd(uint32_t a, uint32_t b)
{
    while (b != 0) {
        uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

// float16 -> 非负整数索引：向 0 截断后取绝对值
__aicore__ inline uint32_t ToIndex(half v)
{
    int32_t iv = static_cast<int32_t>(v);
    return iv < 0 ? static_cast<uint32_t>(-iv) : static_cast<uint32_t>(iv);
}

} // namespace

class KernelGcd123 {
public:
    __aicore__ inline KernelGcd123() {}

    __aicore__ inline void Init(__gm__ uint8_t *self, __gm__ uint8_t *other, __gm__ uint8_t *out,
        const Gcd123TilingData &tiling)
    {
        selfGm_ = reinterpret_cast<__gm__ half *>(self);
        otherGm_ = reinterpret_cast<__gm__ half *>(other);
        outGm_ = reinterpret_cast<__gm__ half *>(out);

        outTotal_ = tiling.outTotal;
        dimSize_[0] = tiling.dimN4;
        dimSize_[1] = tiling.dimN3;
        dimSize_[2] = tiling.dimN2;
        dimSize_[3] = tiling.dimN1;
        selfStride_[0] = tiling.selfStrideN4;
        selfStride_[1] = tiling.selfStrideN3;
        selfStride_[2] = tiling.selfStrideN2;
        selfStride_[3] = tiling.selfStrideN1;
        otherStride_[0] = tiling.otherStrideN4;
        otherStride_[1] = tiling.otherStrideN3;
        otherStride_[2] = tiling.otherStrideN2;
        otherStride_[3] = tiling.otherStrideN1;
    }

    __aicore__ inline void Process()
    {
        // 将输出按元素总数均分到各 AI Core
        uint32_t blockNum = static_cast<uint32_t>(AscendC::GetBlockNum());
        uint32_t blockIdx = static_cast<uint32_t>(AscendC::GetBlockIdx());
        uint32_t perBlock = (outTotal_ + blockNum - 1) / blockNum;
        uint32_t start = blockIdx * perBlock;
        uint32_t end = start + perBlock;
        if (end > outTotal_) {
            end = outTotal_;
        }

        for (uint32_t idx = start; idx < end; ++idx) {
            uint32_t rem = idx;
            uint32_t selfOff = 0;
            uint32_t otherOff = 0;

            // 从最内维 N1 到最外维 N4 逐维还原坐标并累加步长
            uint32_t coord = dimSize_[3] > 0 ? rem % dimSize_[3] : 0;
            rem /= dimSize_[3];
            selfOff += coord * selfStride_[3];
            otherOff += coord * otherStride_[3];

            coord = dimSize_[2] > 0 ? rem % dimSize_[2] : 0;
            rem /= dimSize_[2];
            selfOff += coord * selfStride_[2];
            otherOff += coord * otherStride_[2];

            coord = dimSize_[1] > 0 ? rem % dimSize_[1] : 0;
            rem /= dimSize_[1];
            selfOff += coord * selfStride_[1];
            otherOff += coord * otherStride_[1];

            coord = dimSize_[0] > 0 ? rem % dimSize_[0] : 0;
            selfOff += coord * selfStride_[0];
            otherOff += coord * otherStride_[0];

            half a = selfGm_[selfOff];
            half b = otherGm_[otherOff];
            uint32_t ia = ToIndex(a);
            uint32_t ib = ToIndex(b);
            uint32_t g = ComputeGcd(ia, ib);
            outGm_[idx] = static_cast<half>(g);
        }
    }

private:
    __gm__ half *selfGm_ = nullptr;
    __gm__ half *otherGm_ = nullptr;
    __gm__ half *outGm_ = nullptr;
    uint32_t outTotal_ = 0;
    uint32_t dimSize_[DIM_NUM] = {1, 1, 1, 1};
    uint32_t selfStride_[DIM_NUM] = {0, 0, 0, 0};
    uint32_t otherStride_[DIM_NUM] = {0, 0, 0, 0};
};

// 核函数入口：参数顺序固定为 输入、输出、workspace、tiling
extern "C" __global__ __aicore__ void gcd123(
    GM_ADDR self, GM_ADDR other, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    if (tiling == nullptr) {
        return;
    }
    REGISTER_TILING_DEFAULT(Gcd123TilingData);
    GET_TILING_DATA(tilingData, tiling);

    KernelGcd123 op;
    op.Init(self, other, out, tilingData);
    op.Process();
}

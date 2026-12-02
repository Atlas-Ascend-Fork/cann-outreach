/**
 * Copyright (c) 2026
 * Gcd123 算子 kernel 侧实现（AscendC）
 *
 * 计算语义：
 *   out[i] = gcd( int(self[idx_s(i)]), int(other[idx_o(i)]) )
 *   - int(x)：float16 -> int32，向零截断（3.9 -> 3，-3.9 -> -3）
 *   - gcd(a, b) 使用欧几里得算法，先取绝对值：gcd(0, x) = |x|，gcd(0, 0) = 0
 *   - NaN / Inf / 超出 int32 范围的元素按 0 参与计算
 *   - 结果再按 float16 舍入写回 out
 *
 * 并行方案：
 *   输出元素按 blockLength 均分给各 AI Core；每个 core 用线性下标 i 反解出 4 维坐标
 *   (c0,c1,c2,c3)，再用 host 侧预计算好的 stride 求出 self / other 的源地址：
 *        offset = Σ c_d * stride_d      （被广播的维度 stride_d = 0）
 *   这样无需为 broadcast 写多套分支，任意合法 broadcast 组合都能正确取数。
 */
#include "kernel_operator.h"
#include "../op_host/gcd123_tiling.h"

using namespace AscendC;

namespace {
constexpr int32_t kDimNum = 4;
// float16 能精确表示的最大整数是 2048，超出后按 float16 舍入
constexpr float kInt32Lower = -2147483648.0f;
constexpr float kInt32Upper = 2147483648.0f;

__aicore__ inline int32_t AbsInt(int32_t value)
{
    return (value < 0) ? (-value) : value;
}

/**
 * @brief 欧几里得算法求最大公约数（入参先取绝对值）
 */
__aicore__ inline int32_t GcdInt(int32_t a, int32_t b)
{
    a = AbsInt(a);
    b = AbsInt(b);
    while (b != 0) {
        const int32_t rem = a % b;
        a = b;
        b = rem;
    }
    return a;
}

/**
 * @brief float16 -> int32（向零截断），NaN/Inf/越界统一返回 0
 */
__aicore__ inline int32_t HalfToInt(half value)
{
    const float f = static_cast<float>(value);
    // NaN 与任何数比较都为 false，因此这个条件同时挡掉了 NaN 和 Inf / 越界
    if (!((f > kInt32Lower) && (f < kInt32Upper))) {
        return 0;
    }
    return static_cast<int32_t>(f);
}

/**
 * @brief int32 -> float16
 */
__aicore__ inline half IntToHalf(int32_t value)
{
    return static_cast<half>(static_cast<float>(value));
}
}  // namespace

/**
 * @brief gcd123 的 kernel 主体
 */
class Gcd123Kernel {
public:
    __aicore__ inline Gcd123Kernel() {}

    /**
     * @brief 初始化：绑定 GM、缓存 tiling 参数
     */
    template <class TilingDataType>
    __aicore__ inline void Init(GM_ADDR self, GM_ADDR other, GM_ADDR out, const TilingDataType& tilingData)
    {
        selfGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(self));
        otherGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(other));
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out));

        totalLength_ = static_cast<int64_t>(tilingData.totalLength);
        blockLength_ = static_cast<int64_t>(tilingData.blockLength);
        for (int32_t d = 0; d < kDimNum; ++d) {
            outShape_[d] = tilingData.outShape[d];
            selfStride_[d] = tilingData.selfStride[d];
            otherStride_[d] = tilingData.otherStride[d];
        }
    }

    /**
     * @brief 主流程：每个 core 处理 [start, end) 区间内的输出元素
     */
    __aicore__ inline void Process()
    {
        if ((totalLength_ <= 0) || (blockLength_ <= 0)) {
            return;
        }
        const int64_t start = static_cast<int64_t>(GetBlockIdx()) * blockLength_;
        if (start >= totalLength_) {
            return;
        }
        int64_t end = start + blockLength_;
        if (end > totalLength_) {
            end = totalLength_;
        }

        for (int64_t i = start; i < end; ++i) {
            const int32_t outOffset = static_cast<int32_t>(i);
            const int32_t selfOffset = CalcSrcOffset(outOffset, selfStride_);
            const int32_t otherOffset = CalcSrcOffset(outOffset, otherStride_);
            const half selfValue = selfGm_.GetValue(static_cast<uint64_t>(selfOffset));
            const half otherValue = otherGm_.GetValue(static_cast<uint64_t>(otherOffset));
            const int32_t result = GcdInt(HalfToInt(selfValue), HalfToInt(otherValue));
            outGm_.SetValue(static_cast<uint64_t>(outOffset), IntToHalf(result));
        }
    }

private:
    /**
     * @brief 由输出的线性下标反解 4 维坐标，并按 stride 折算成输入侧地址
     * @param[in] outOffset 输出线性下标
     * @param[in] stride    输入侧步长（广播维为 0）
     */
    __aicore__ inline int32_t CalcSrcOffset(int32_t outOffset, const int32_t* stride) const
    {
        int32_t offset = 0;
        int32_t left = outOffset;
        for (int32_t d = kDimNum - 1; d >= 0; --d) {
            const int32_t dimSize = outShape_[d];
            if (dimSize > 1) {
                const int32_t coord = left % dimSize;
                left = left / dimSize;
                offset += coord * stride[d];
            }
            // dimSize == 1 时该维坐标恒为 0，跳过取模除法
        }
        return offset;
    }

private:
    GlobalTensor<half> selfGm_;
    GlobalTensor<half> otherGm_;
    GlobalTensor<half> outGm_;
    int32_t outShape_[kDimNum] = {1, 1, 1, 1};
    int32_t selfStride_[kDimNum] = {0, 0, 0, 0};
    int32_t otherStride_[kDimNum] = {0, 0, 0, 0};
    int64_t totalLength_ = 0;
    int64_t blockLength_ = 0;
};

/**
 * @brief AscendC 核函数入口
 *
 * 函数名 = 算子类型名全小写（Gcd123 -> gcd123），由框架按此规则匹配，
 * 参数顺序固定为：输入0、输入1、输出0、workspace、tiling。
 */
extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                             GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    Gcd123Kernel op;
    op.Init(self, other, out, tilingData);
    op.Process();
}

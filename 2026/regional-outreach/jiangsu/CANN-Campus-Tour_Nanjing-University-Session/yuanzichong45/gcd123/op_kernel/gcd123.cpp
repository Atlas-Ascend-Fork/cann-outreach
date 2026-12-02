/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * @file gcd123.cpp
 *
 * @brief gcd123 算子 Kernel 侧实现: out = gcd(|self|, |other|), 逐元素计算, 支持 Broadcast
 *
 * 实现思路:
 *   - Host 侧按 AI Core 切分输出 (广播后) 张量, 每个 AI Core 负责输出线性索引上的一段连续区间;
 *   - Kernel 侧对负责的每个输出元素:
 *       1. 按输出 shape 将线性索引拆解为 4 维索引 (行主序, 第 4 维为最内维);
 *       2. 按 Broadcast 规则分别映射到 self / other 的线性索引 (某维输入为 1 时该维取 0);
 *       3. 读取两个输入, 取绝对值并截断为整数, 用欧几里得算法求最大公约数 (标量运算);
 *       4. 结果按 float16 写回输出。
 *
 * 说明: 本实现对任意合法 Broadcast shape 保证正确性;
 *       同 shape 输入场景下可进一步使用 DataCopy 流水线 + 向量 API 优化性能。
 */
#include "kernel_operator.h"

#include "../op_host/gcd123_tiling.h"

using namespace AscendC;
using namespace optiling;

class KernelGcd123 {
public:
    __aicore__ inline KernelGcd123() {}

    /**
     * @brief 初始化: 计算本 AI Core 负责的输出数据区间
     */
    __aicore__ inline void Init(GM_ADDR selfAddr, GM_ADDR otherAddr, GM_ADDR outAddr, const Gcd123TilingData &tiling)
    {
        tiling_ = &tiling;
        const uint32_t coreId = GetBlockIdx();
        if (coreId < tiling_.blockNum - 1) {
            coreStart_ = coreId * tiling_.numPerCore;
            coreLen_ = tiling_.numPerCore;
        } else {
            coreStart_ = coreId * tiling_.numPerCore;
            coreLen_ = tiling_.tailNum;
        }
        selfGm_ = (__gm__ float16_t *)selfAddr;
        otherGm_ = (__gm__ float16_t *)otherAddr;
        outGm_ = (__gm__ float16_t *)outAddr;
    }

    /**
     * @brief 核心处理函数: 逐元素计算本 AI Core 负责的输出区间
     */
    __aicore__ inline void Process()
    {
        for (uint32_t i = coreStart_; i < coreStart_ + coreLen_; ++i) {
            ComputeOne(i);
        }
    }

private:
    // 欧几里得算法求最大公约数: gcd(a, 0) = a, gcd(0, b) = b, gcd(0, 0) = 0
    __aicore__ inline uint32_t GcdScalar(uint32_t a, uint32_t b) const
    {
        while (b != 0) {
            const uint32_t r = a % b;
            a = b;
            b = r;
        }
        return a;
    }

    // float16 输入 -> 非负整数 (取绝对值后截断)
    __aicore__ inline uint32_t ToAbsInt32(float16_t v) const
    {
        const float f = static_cast<float>(v);
        const float af = (f < 0.0f) ? -f : f;
        return static_cast<uint32_t>(af);
    }

    // 计算单个输出元素
    __aicore__ inline void ComputeOne(uint32_t i)
    {
        const Gcd123TilingData &t = *tiling_;

        // 1. 输出线性索引 -> 4 维索引 (行主序, outDim3 为最内维)
        uint32_t tmp = i;
        const uint32_t o3 = tmp % t.outDim3;
        tmp /= t.outDim3;
        const uint32_t o2 = tmp % t.outDim2;
        tmp /= t.outDim2;
        const uint32_t o1 = tmp % t.outDim1;
        tmp /= t.outDim1;
        const uint32_t o0 = tmp;

        // 2. Broadcast 映射: 输入某维为 1 时, 该维索引取 0
        const uint32_t s0 = (t.selfDim0 == 1) ? 0 : o0;
        const uint32_t s1 = (t.selfDim1 == 1) ? 0 : o1;
        const uint32_t s2 = (t.selfDim2 == 1) ? 0 : o2;
        const uint32_t s3 = (t.selfDim3 == 1) ? 0 : o3;
        const uint32_t selfIdx = ((s0 * t.selfDim2 + s2) * t.selfDim1 + s1) * t.selfDim3 + s3;

        const uint32_t r0 = (t.otherDim0 == 1) ? 0 : o0;
        const uint32_t r1 = (t.otherDim1 == 1) ? 0 : o1;
        const uint32_t r2 = (t.otherDim2 == 1) ? 0 : o2;
        const uint32_t r3 = (t.otherDim3 == 1) ? 0 : o3;
        const uint32_t otherIdx = ((r0 * t.otherDim2 + r2) * t.otherDim1 + r1) * t.otherDim3 + r3;

        // 3. 读取输入并求最大公约数
        const uint32_t a = ToAbsInt32(selfGm_[selfIdx]);
        const uint32_t b = ToAbsInt32(otherGm_[otherIdx]);
        const uint32_t g = GcdScalar(a, b);

        // 4. 结果写回 (float16)
        outGm_[i] = static_cast<float16_t>(static_cast<float>(g));
    }

private:
    const Gcd123TilingData *tiling_ = nullptr;
    uint32_t coreStart_ = 0; // 本 Core 负责的输出起始元素下标
    uint32_t coreLen_ = 0;   // 本 Core 负责的输出元素个数

    __gm__ float16_t *selfGm_ = nullptr;
    __gm__ float16_t *otherGm_ = nullptr;
    __gm__ float16_t *outGm_ = nullptr;
};

/**
 * @brief gcd123 算子 kernel 入口
 * 参数顺序: 输入 (self, other), 输出 (out), workspace, tiling (框架规定, 请勿调整)
 */
extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelGcd123 op;
    op.Init(self, other, out, tilingData);
    op.Process();
}

/**
 * @file gcd123.cpp
 * @brief gcd123（Gcd，最大公约数）算子 Kernel 侧实现。
 *
 * 计算语义：
 *   1. 把 float16 输入四舍五入成非负整数（负数取绝对值），得到 a、b
 *   2. 用欧几里得算法求 gcd(a, b)，约定 gcd(a, 0) = a、gcd(0, 0) = 0
 *   3. 结果转回 float16 写回 out
 *
 * 广播语义：
 *   Host 侧 Tiling 已经把「输入在输出各维上的步长」算好，广播维步长为 0。
 *   Kernel 只需把 out 的线性下标拆成 4 维坐标，再按步长加权求和即可定位源元素：
 *       offset = i0 * stride0 + i1 * stride1 + i2 * stride2 + i3 * stride3
 *   当输入与 out 完全同 Shape 时，offset 就等于线性下标，走快路径跳过坐标拆分。
 *
 * 实现选择：AscendC 没有取最大公约数的向量指令，GCD 本质是逐元素标量运算，
 *   因此这里用标量单元实现（读 GM -> 标量计算 -> 写 GM），按核切分输出区间并行。
 */
#include "kernel_operator.h"

// 复用 Host 侧定义的 TilingData 结构，保证两侧字段布局完全一致
#include "../op_host/gcd123_tiling.h"

using namespace AscendC;

namespace {
constexpr uint32_t kDimNum = optiling::GCD123_MAX_DIM_NUM;

/**
 * @brief float16 -> 非负整数（四舍五入，负数取绝对值）
 * @note  float16 只能精确表示 |x| <= 2048 的整数，超出范围时由调用方保证语义可接受
 */
__aicore__ inline uint32_t HalfToNonNegativeInt(half value)
{
    const float floatValue = static_cast<float>(value);
    const float rounded = (floatValue >= 0.0f) ? (floatValue + 0.5f) : (floatValue - 0.5f);
    const int32_t intValue = static_cast<int32_t>(rounded);
    return (intValue < 0) ? static_cast<uint32_t>(-intValue) : static_cast<uint32_t>(intValue);
}

/**
 * @brief 非负整数 -> float16
 */
__aicore__ inline half NonNegativeIntToHalf(uint32_t value)
{
    return static_cast<half>(static_cast<float>(value));
}

/**
 * @brief 欧几里得算法求最大公约数：gcd(a, 0) = a，gcd(0, 0) = 0
 */
__aicore__ inline uint32_t CalcGcd(uint32_t lhs, uint32_t rhs)
{
    while (rhs != 0U) {
        const uint32_t remainder = lhs % rhs;
        lhs = rhs;
        rhs = remainder;
    }
    return lhs;
}
} // namespace

/**
 * @brief gcd123 核函数入口
 * @param [in]  self      输入 1，数据类型 float16
 * @param [in]  other     输入 2，数据类型 float16
 * @param [out] out       输出，Shape 为 self 与 other 广播后的 Shape
 * @param [in]  workspace 系统 workspace，本算子不使用
 * @param [in]  tiling    TilingData 在 GM 上的地址
 */
extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                             GM_ADDR workspace, GM_ADDR tiling)
{
    // 本算子只使用标量计算单元，固定为 AIV-only 调度，避免同一份计算在 AIC / AIV 上重复执行
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    // 显式指定 Tiling 结构体类型反序列化
    GET_TILING_DATA_WITH_STRUCT(Gcd123TilingData, tilingData, tiling);

    // 标量实现不申请 workspace，入参仅为满足核函数固定签名
    (void)workspace;

    const uint32_t totalLength = tilingData.get_totalLength();
    if (totalLength == 0U) {
        return;
    }

    GlobalTensor<half> selfGlobal;
    GlobalTensor<half> otherGlobal;
    GlobalTensor<half> outGlobal;
    selfGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(self), tilingData.get_selfLength());
    otherGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(other), tilingData.get_otherLength());
    outGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(out), totalLength);

    const uint32_t blockNum = (tilingData.get_usedBlockNum() == 0U) ? 1U : tilingData.get_usedBlockNum();
    const uint32_t blockIndex = static_cast<uint32_t>(GetBlockIdx());
    if (blockIndex >= blockNum) {
        return;
    }

    // 与 Host 侧 Tiling 约定一致的切分方式：连续分段，每核 ceil(totalLength / blockNum) 个元素
    const uint32_t lengthPerCore = (totalLength + blockNum - 1U) / blockNum;
    const uint32_t startIndex = blockIndex * lengthPerCore;
    if (startIndex >= totalLength) {
        return;
    }
    uint32_t endIndex = startIndex + lengthPerCore;
    if (endIndex > totalLength) {
        endIndex = totalLength;
    }

    const bool selfSameShape = (tilingData.get_selfNeedBroadcast() == 0U);
    const bool otherSameShape = (tilingData.get_otherNeedBroadcast() == 0U);

    if (selfSameShape && otherSameShape) {
        // 快路径：两个输入都与 out 同 Shape，线性下标即源下标
        for (uint32_t index = startIndex; index < endIndex; ++index) {
            const uint32_t gcdValue = CalcGcd(HalfToNonNegativeInt(selfGlobal.GetValue(index)),
                                              HalfToNonNegativeInt(otherGlobal.GetValue(index)));
            outGlobal.SetValue(index, NonNegativeIntToHalf(gcdValue));
        }
        return;
    }

    // 通用路径：把 out 的线性下标拆成 4 维坐标，再按各自的广播步长定位源元素
    const uint32_t outDim0 = tilingData.get_outDim0();
    const uint32_t outDim1 = tilingData.get_outDim1();
    const uint32_t outDim2 = tilingData.get_outDim2();
    const uint32_t outDim3 = tilingData.get_outDim3();
    const uint32_t selfStride[kDimNum] = {tilingData.get_selfStride0(), tilingData.get_selfStride1(),
                                          tilingData.get_selfStride2(), tilingData.get_selfStride3()};
    const uint32_t otherStride[kDimNum] = {tilingData.get_otherStride0(), tilingData.get_otherStride1(),
                                           tilingData.get_otherStride2(), tilingData.get_otherStride3()};

    for (uint32_t index = startIndex; index < endIndex; ++index) {
        uint32_t remaining = index;
        const uint32_t coord3 = remaining % outDim3;
        remaining /= outDim3;
        const uint32_t coord2 = remaining % outDim2;
        remaining /= outDim2;
        const uint32_t coord1 = remaining % outDim1;
        const uint32_t coord0 = remaining / outDim1;

        const uint32_t selfOffset = selfSameShape ? index
                                    : (coord0 * selfStride[0] + coord1 * selfStride[1] +
                                       coord2 * selfStride[2] + coord3 * selfStride[3]);
        const uint32_t otherOffset = otherSameShape ? index
                                     : (coord0 * otherStride[0] + coord1 * otherStride[1] +
                                        coord2 * otherStride[2] + coord3 * otherStride[3]);

        const uint32_t gcdValue = CalcGcd(HalfToNonNegativeInt(selfGlobal.GetValue(selfOffset)),
                                          HalfToNonNegativeInt(otherGlobal.GetValue(otherOffset)));
        outGlobal.SetValue(index, NonNegativeIntToHalf(gcdValue));
    }
}

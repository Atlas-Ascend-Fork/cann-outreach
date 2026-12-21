/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子 tiling 参数定义与计算工具（Host 侧与 Kernel 侧共享）。
 *
 * 算子功能：z = x + y（逐元素加法）
 * 输入：x [N2, N1] float16 ND，y [N2, N1] float16 ND
 * 输出：z [N2, N1] float16 ND
 *
 * 说明：
 *   - 本文件同时被 op_host（tiling 计算）与 op_kernel（读取 tiling 参数）引用。
 *   - Tiling 结构体需保持 POD（Plain Old Data）以便在 Host 与 Device 之间传递。
 */

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>
#include <cstddef>

namespace AddCustomTiling {

    // 对齐单位：Ascend C 数据搬运以 32 字节为单位，
    // float16 每元素 2 字节，故对齐单位为 16 个元素。
    constexpr int32_t ALIGN_SIZE = 16;

    /**
     * @brief tiling 计算结果结构体（Host 计算，Kernel 读取）。
     *
     * 字段说明：
     *   - totalLength:  输入张量元素总数（N2 * N1）。
     *   - blockFactor:  单核每次处理的元素数（已按 ALIGN_SIZE 对齐）。
     *   - usedCoreNum:  实际参与计算的核数。
     *   - tailLength:   最后一个非整块（尾块）的元素数，0 表示无尾块。
     *   - blockNum:     每核需要循环处理的块数（含尾块则为 1）。
     *   - repeatTime:   每次循环内部按 UB 容量切分的重复次数（简化实现中为 1）。
     */
    struct TilingData {
        uint64_t totalLength;   ///< 元素总数
        uint64_t blockFactor;   ///< 单核单次处理元素数（对齐后）
        uint32_t usedCoreNum;   ///< 实际使用核数
        uint64_t tailLength;    ///< 尾块元素数（0 表示无尾块）
        uint32_t blockNum;     ///< 每核循环块数
        uint32_t repeatTime;    ///< 每次循环内重复次数（简化为 1）
    };

    /**
     * @brief 向上对齐到 alignSize 的整数倍。
     */
    inline uint64_t alignUp(uint64_t value, uint32_t alignSize)
    {
        return ((value + alignSize - 1) / alignSize) * alignSize;
    }

    /**
     * @brief 计算 add_custom 算子的 tiling 参数。
     *
     * @param totalLength 输入元素总数（N2 * N1）。
     * @param availableCores 可用核数上限（通常取设备核数，如 910 为 20/24/32 等）。
     * @return TilingData 计算结果。
     *
     * 策略说明：
     *   - 单核单次处理元素数 blockFactor 按 ALIGN_SIZE(16) 对齐。
     *   - 核数上限由外部给定（如 20），实际使用核数按数据量自适应缩减，
     *     避免小数据量时核间负载不均。
     *   - 数据量不足一核时仅使用 1 核。
     */
    inline TilingData computeTiling(uint64_t totalLength, uint32_t availableCores)
    {
        TilingData data;
        data.totalLength = totalLength;

        // 1) 单核单次处理元素数：默认取 4096（fp16 下约 8KB，适配 UB），并按 16 对齐。
        uint64_t blockFactor = alignUp(4096, ALIGN_SIZE);

        // 2) 根据数据量决定实际使用核数，避免过度切分。
        uint32_t usedCoreNum = availableCores;
        if (usedCoreNum == 0) {
            usedCoreNum = 1;
        }
        uint64_t minElementsPerCore = blockFactor;  // 每核至少处理一个对齐块
        uint64_t maxCoresByData = totalLength / minElementsPerCore;
        if (maxCoresByData == 0) {
            maxCoresByData = 1;
        }
        if (usedCoreNum > maxCoresByData) {
            usedCoreNum = static_cast<uint32_t>(maxCoresByData);
        }

        // 3) 每核处理总量与块数划分。
        uint64_t perCoreLength = (totalLength + usedCoreNum - 1) / usedCoreNum;
        perCoreLength = alignUp(perCoreLength, ALIGN_SIZE);

        uint32_t blockNum = static_cast<uint32_t>((perCoreLength + blockFactor - 1) / blockFactor);
        data.blockFactor = blockFactor;
        data.usedCoreNum = usedCoreNum;
        data.blockNum = blockNum;
        data.repeatTime = 1;  // 简化实现：单次循环处理一个 blockFactor

        // 4) 尾块长度：最后一块可能不足 blockFactor。
        uint64_t coveredLength = static_cast<uint64_t>(blockNum - 1) * blockFactor;
        if (coveredLength < perCoreLength) {
            data.tailLength = perCoreLength - coveredLength;
        } else {
            data.tailLength = 0;
        }

        return data;
    }

} // namespace AddCustomTiling

#endif // ADD_CUSTOM_TILING_H

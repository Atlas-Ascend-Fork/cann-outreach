/**
 * @file add_custom_tiling.cpp
 * @brief add_custom 算子 tiling 计算实现（Host 侧）。
 *
 * 职责：
 *   - 根据输入张量 shape [N2, N1] 计算元素总数；
 *   - 调用 AddCustomTiling::computeTiling 得到 tiling 参数；
 *   - 将 tiling 参数序列化到输出缓冲区，供 Kernel 侧读取。
 *
 * 说明：
 *   - 实际工程中 tiling 函数由框架（如 ACL / GE）回调，此处提供独立可编译的
 *     参考实现，便于理解与单元测试。
 *   - 序列化格式：按 TilingData 结构体字段顺序逐字段写入（小端，8/4 字节对齐）。
 */

#include "add_custom_tiling.h"

#include <cstring>
#include <vector>

namespace AddCustomTiling {

    /**
     * @brief 将 tiling 参数写入缓冲区（供 Kernel 侧解析）。
     *
     * @param out     输出缓冲区（调用方保证容量足够）。
     * @param outSize 输出缓冲区容量（字节）。
     * @param data    待序列化的 tiling 数据。
     * @return 实际写入字节数；若容量不足返回 -1。
     */
    inline int64_t serializeTiling(uint8_t *out, int64_t outSize, const TilingData &data)
    {
        // 序列化布局：totalLength(8) + blockFactor(8) + usedCoreNum(4) +
        //             tailLength(8) + blockNum(4) + repeatTime(4) = 36 字节。
        // 为便于 Kernel 侧对齐读取，tailLength 前插入 4 字节 padding。
        constexpr int64_t kSerializedSize = 8 + 8 + 4 + 4 + 8 + 4 + 4; // 40 字节
        if (out == nullptr || outSize < kSerializedSize) {
            return -1;
        }

        int64_t offset = 0;
        auto writeField = [&out, &offset](const void *src, size_t len) {
            std::memcpy(out + offset, src, len);
            offset += static_cast<int64_t>(len);
        };

        writeField(&data.totalLength, sizeof(data.totalLength));   // 8
        writeField(&data.blockFactor, sizeof(data.blockFactor));   // 8
        writeField(&data.usedCoreNum, sizeof(data.usedCoreNum));   // 4
        // padding 4 字节，使 tailLength 8 字节对齐
        uint32_t padding = 0;
        writeField(&padding, sizeof(padding));                     // 4
        writeField(&data.tailLength, sizeof(data.tailLength));     // 8
        writeField(&data.blockNum, sizeof(data.blockNum));         // 4
        writeField(&data.repeatTime, sizeof(data.repeatTime));     // 4

        return offset;
    }

    /**
     * @brief 对外暴露的 tiling 计算入口。
     *
     * @param shape         输入 shape，二维 [N2, N1]。
     * @param shapeDim     shape 维度数（应为 2）。
     * @param availableCores 可用核数上限。
     * @param outTiling    输出 tiling 序列化缓冲区。
     * @param outTilingSize 输出缓冲区容量（字节）。
     * @return 0 成功；非 0 失败。
     */
    int64_t addCustomTilingFunc(const int64_t *shape, int64_t shapeDim,
                               uint32_t availableCores,
                               uint8_t *outTiling, int64_t outTilingSize)
    {
        if (shape == nullptr || shapeDim != 2) {
            return -1;  // 仅支持二维输入
        }

        uint64_t n2 = static_cast<uint64_t>(shape[0]);
        uint64_t n1 = static_cast<uint64_t>(shape[1]);
        uint64_t totalLength = n2 * n1;

        TilingData data = computeTiling(totalLength, availableCores);
        return serializeTiling(outTiling, outTilingSize, data);
    }

} // namespace AddCustomTiling

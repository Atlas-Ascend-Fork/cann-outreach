#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

namespace optiling {

/**
 * AddCustom 的 tiling 数据结构。
 * Host 侧计算完成后通过 TilingData 传递给 Kernel 侧。
 */
struct AddCustomTilingData {
    uint32_t totalLength;  // 张量元素总数 N2 * N1
    uint32_t tileNum;      // 每个核处理的分块数
    uint32_t blockLength;  // 每个分块的平均长度（元素个数）
    uint32_t tailLength;   // 最后一个分块的剩余长度（元素个数）
};

}  // namespace optiling

#endif  // ADD_CUSTOM_TILING_H

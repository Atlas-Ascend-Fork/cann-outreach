/**
 * add_custom 算子 Tiling 参数定义。
 *
 * 该结构体在 Host 侧填充后下发，Kernel 侧按相同内存布局反序列化。
 * 注意：字段顺序与类型必须与 Kernel 侧解析严格一致。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

struct AddCustomTilingData {
    uint32_t totalLength; // 张量元素总数（所有维度之积）
    uint32_t tileNum;     // 单个 AI Core 内数据分片次数
};

#endif // ADD_CUSTOM_TILING_H

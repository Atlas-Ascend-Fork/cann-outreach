/*
 * add_custom Tiling 参数定义
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

// Tiling 结构体: 存储分块计算所需的参数
struct AddCustomTilingData {
    uint64_t total_count;   // 总元素数 N2 * N1
    uint32_t num_core;     // 使用的核数
    uint32_t core_num;     // 每核处理的元素数
    uint32_t repeat_times; // 重复次数
};

// Tiling 函数: 根据输入 shape 和芯片核数计算分块参数
static ge::graphStatus TilingFunc(gert::TilingContext *context) {
    AddCustomTilingData *tiling = context->GetRawTilingData()->GetData();
    GE_CHECK_NOTNULL(tiling);

    // 获取输入 shape
    const gert::Shape *x_shape = context->GetInputShape(0);
    GE_CHECK_NOTNULL(x_shape);
    if (x_shape->GetDimNum() != 2) {
        OP_LOGE("add_custom", "Expected 2D input, got %zu dims", x_shape->GetDimNum());
        return ge::GRAPH_FAILED;
    }

    uint64_t n1 = static_cast<uint64_t>(x_shape->GetDim(1));
    uint64_t n2 = static_cast<uint64_t>(x_shape->GetDim(0));
    uint64_t total = n1 * n2;

    // 获取核数信息
    uint32_t num_core = context->GetTilingRunInfo().GetSocState()->GetBlockNum();
    uint32_t core_num = 0;

    // 每个核至少处理一个元素
    if (total <= static_cast<uint64_t>(num_core)) {
        core_num = static_cast<uint32_t>(total);
        tiling->core_num = 1;
        tiling->repeat_times = 1;
    } else {
        // 每个核处理的元素数 = total / num_core, 向上取整
        core_num = static_cast<uint32_t>((total + num_core - 1) / num_core);
        tiling->core_num = core_num;
        tiling->repeat_times = 1;
    }

    tiling->total_count = total;
    tiling->num_core = num_core;

    context->SetBlockDim(core_num);

    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

#endif  // ADD_CUSTOM_TILING_H
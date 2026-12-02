/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 *
 * This program is free software; you can redistribute it and/or modify it
 * under the terms and conditions of the Ubuntu License Version 10, which
 * is available at https://www.ubuntu.com/legal/terms-and-policies/
 * open-source-licences/ubuntu-license-10. If a copy of the license was
 * not distributed with this file, you can obtain one at
 * https://www.ubuntu.com/legal/terms-and-policies/open-source-licences/ubuntu-license-10.
 *
 * SPDX-License-Identifier: UPL-1.0
 *
 * add_custom 算子 Host 侧实现，包含三部分内容：
 *   1. namespace optiling：Tiling 函数，计算并写入 TilingData；
 *   2. namespace ge：InferShape / InferDataType，推导输出 shape 与数据类型；
 *   3. namespace ops：算子原型注册（OpDef + OP_ADD）。
 */

#include <cstddef>
#include <cstdint>

#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
// 参与计算的核数（Block 数），需与 Kernel 侧 GetBlockNum() 配套
const uint32_t NUM_BLOCKS = 8;
// 每个核上数据切分的分块数量，需与 Kernel 侧 BUFFER_NUM、STATIC_TILE_LENGTH 配套
const uint32_t TILE_NUM = 8;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 总计算数据量 = 输入 x 的元素个数（2 维 [N2, N1] 时即 N2 * N1）
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    context->SetSimdNumBlocks(NUM_BLOCKS);

    // 获取 TilingData 结构体并写入调度信息
    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->tileNum = TILE_NUM;

    // 本算子不需要额外 workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
// 输出 shape 与输入 x 保持一致
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

// 输出数据类型与输入保持一致（float16）
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
// 算子原型：定义输入输出及 Tiling 实现，并与 AI 处理器配置绑定
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            // 构建目标 AI 处理器系列，请与 CMakeLists.txt 中的 ASCEND_SOC_SERIES 保持一致；
            // 按实际硬件修改（如 ascend910b / ascend310b 等）
            .AddConfig("ascend910b");
    }
};
// 注册算子原型
OP_ADD(AddCustom);
}  // namespace ops

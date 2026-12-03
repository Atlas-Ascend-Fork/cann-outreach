/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file square_tiling.cpp
 * \brief Square 算子 Tiling：totalNum / blockFactor / ubFactor 切分 + SetBlockDim
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/square_tiling_data.h"
#include "../op_kernel/square_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t BLOCK_DIM = 8;                  // 启动核数
constexpr uint32_t TILE_NUM = 8;                   // 单核内分块数
constexpr int64_t RESERVED_UB_BYTES = 8 * 1024;    // 预留 UB
constexpr int64_t UB_TENSOR_COUNT = 4;             // 1 输入×2 + 1 输出×2（双缓冲）

static ge::graphStatus SquareTilingFunc(gert::TilingContext* context)
{
    // 1. dtype -> tilingKey 分派（schMode 0=half, 1=float）
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dataType = inputDesc->GetDataType();
    uint32_t schMode = (dataType == ge::DT_FLOAT16) ? SQUARE_TPL_SCH_MODE_0 : SQUARE_TPL_SCH_MODE_1;
    ASCENDC_TPL_SEL_PARAM(context, schMode);

    // 2. workspace slot（即使为 0 也必须声明）
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = 0;

    // 3. 总元素数
    auto xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    auto storageShape = xShape->GetStorageShape();
    int64_t totalNum = 1;
    for (size_t i = 0; i < storageShape.GetDimNum(); i++) {
        totalNum *= storageShape.GetDim(i);
    }
    if (totalNum < 0) {
        totalNum = 0;
    }

    SquareTilingData* tiling = context->GetTilingData<SquareTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    if (totalNum == 0) {
        tiling->totalNum = 0;
        tiling->blockFactor = 0;
        tiling->ubFactor = 0;
        context->SetBlockDim(1);
        return ge::GRAPH_SUCCESS;
    }

    // 4. 平台信息
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    int64_t typeSize = (dataType == ge::DT_FLOAT16) ? 2 : 4;
    int64_t ubBlockSize = GetUbBlockSize(context);         // 32B
    int64_t alignElems = ubBlockSize / typeSize;           // fp32: 8, fp16: 16

    // 5. 多核切分：totalNum 均分到 BLOCK_DIM 个核，blockFactor 按 32B 向上对齐
    int64_t coreNum = BLOCK_DIM;
    totalNum = static_cast<int64_t>(totalNum);
    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), alignElems);
    if (blockFactor == 0) {
        blockFactor = 1;
    }
    int64_t usedCoreNum = CeilDiv(totalNum, blockFactor);
    if (usedCoreNum > coreNum) {
        usedCoreNum = coreNum;
    }

    // 6. UB 切分：单核单次处理量 = min(blockFactor/TILE_NUM, UB 可容纳上限)
    int64_t maxUbElems = FloorAlign(
        FloorDiv(static_cast<int64_t>(ubSize) - RESERVED_UB_BYTES, UB_TENSOR_COUNT * typeSize), alignElems);
    if (maxUbElems < alignElems) {
        maxUbElems = alignElems;
    }
    int64_t ubFactor = FloorAlign(FloorDiv(blockFactor, static_cast<int64_t>(TILE_NUM)), alignElems);
    if (ubFactor == 0) {
        ubFactor = (blockFactor < alignElems) ? blockFactor : alignElems;
    }
    if (ubFactor > maxUbElems) {
        ubFactor = maxUbElems;
    }

    // 7. 写 TilingData 并设置启动核数
    tiling->totalNum = static_cast<uint32_t>(totalNum);
    tiling->blockFactor = static_cast<uint32_t>(blockFactor);
    tiling->ubFactor = static_cast<uint32_t>(ubFactor);
    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSquare([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SquareCompileInfo {}; // 必须定义，入图场景依赖

IMPL_OP_OPTILING(Square).Tiling(SquareTilingFunc).TilingParse<SquareCompileInfo>(TilingParseForSquare);

} // namespace optiling

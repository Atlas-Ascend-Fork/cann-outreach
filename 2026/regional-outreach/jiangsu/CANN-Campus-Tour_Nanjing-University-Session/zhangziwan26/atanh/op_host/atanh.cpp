/**
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the MIT License.
 *
 * atanh.cpp
 *
 * atanh 算子 Host 侧实现：负责算子注册与 tiling 数据计算。
 *
 * 算子说明：
 *   - 算子名称：atanh
 *   - 输入：1 个 4 维 float16 张量，如 [N4, N3, N2, N1]
 *   - 输出：1 个与输入同形状的 4 维 float16 张量
 *   - 计算：对每个元素 x 求双曲正切反函数 atanh(x) = 0.5 * ln((1+x)/(1-x))
 *   - 数据格式：ND
 */

#include <algorithm>
#include <vector>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/data_type.h"
#include "tiling/tiling_api.h"
#include "tiling/tiling_base.h"
#include "tiling/tiling_error.h"
#include "tiling/types.h"
#include "op_api/common.h"
#include "op_api/tiling_api.h"
#include "utils/log_util.h"
#include "utils/tiling_base.h"
#include "utils/tiling_data_base.h"

#include "atanh_tiling.h"

namespace ge {

namespace atanh_host {

using AscendCPlatform = tiling::platform::PlatformAscendC;

/* 一次 UB 迭代最多处理的元素数。
 * float16 每个元素 2 字节，1024 个元素占 2 KB；Kernel 侧同时保留
 * 输入、输出与若干中间缓冲区，总量仍远小于各 Ascend 芯片的 UB 容量。 */
constexpr uint64_t ATANH_MAX_BLOCK_DIM = 1024;

/*
 * atanh 算子的 TilingData 生成器。
 *
 * 框架在构图（tiling）阶段调用 Init：根据输入张量的形状与设备 AICore
 * 数量，把元素总数均匀切分给各 AICore，并在每个 AICore 内部按 blockDim
 * 切分为若干 block，供 Kernel 侧逐块搬运与计算。
 */
class AtanhTiling : public tiling::TilingBase {
public:
    using TilingData = atanh::TilingData;

    ge::graphStatus Init(const ge::TensorDescPtrList &inputList,
                         const ge::TensorDescPtrList &outputList,
                         const ge::OperatorParamPtrList &auxInputList,
                         const ge::OperatorParamPtrList &auxOutputList,
                         const ge::AICoreInfo &aiCoreInfo) override {
        (void)auxInputList;
        (void)auxOutputList;

        if (inputList.empty() || outputList.empty()) {
            GE_LOGA(WARN, "atanh: input or output tensor list is empty");
            return ge::GRAPH_FAILED;
        }

        /* 1. 校验输入/输出形状一致，并计算元素总数。 */
        const auto &inputDesc = inputList.at(0);
        const auto &outputDesc = outputList.at(0);
        if (!inputDesc->GetShape().equal(outputDesc->GetShape())) {
            GE_LOGA(WARN, "atanh: input and output shape are not equal");
            return ge::GRAPH_FAILED;
        }

        const auto &shape = inputDesc->GetShape();
        uint64_t totalElements = 1;
        for (size_t dim = 0; dim < shape.size(); ++dim) {
            totalElements *= static_cast<uint64_t>(shape[dim]);
        }
        if (totalElements == 0) {
            GE_LOGA(WARN, "atanh: input tensor contains 0 elements");
            return ge::GRAPH_FAILED;
        }

        /* 2. 读取设备 AICore 数量。 */
        const uint32_t coreCount = static_cast<uint32_t>(aiCoreInfo.GetCoreCount());
        if (coreCount == 0) {
            GE_LOGA(WARN, "atanh: AICore count is zero");
            return ge::GRAPH_FAILED;
        }

        /* 3. 把元素总数切分给各 AICore（最后一个 AICore 承接余数）。 */
        TilingData tilingData;
        tilingData.coreCount = coreCount;
        tilingData.perCoreCount = totalElements / coreCount;
        const uint64_t remainder = totalElements % coreCount;
        tilingData.lastCoreCount = tilingData.perCoreCount + remainder;

        /* 4. 每个 AICore 内部再按 blockDim 切分为若干 block。 */
        const uint64_t countPerCore =
            std::max(tilingData.perCoreCount, static_cast<uint64_t>(1));
        tilingData.blockDim = std::min(ATANH_MAX_BLOCK_DIM, countPerCore);
        tilingData.blockNumPerCore = countPerCore / tilingData.blockDim;
        const uint64_t blockRemainder = countPerCore % tilingData.blockDim;
        tilingData.lastBlockLen =
            (blockRemainder == 0) ? tilingData.blockDim : blockRemainder;

        /* 5. 序列化 tiling 数据，供 Kernel 侧读取。 */
        this->SetTilingData(tilingData);
        return ge::GRAPH_SUCCESS;
    }
};

REGISTER_TILING_DATA_BUILDER(AtanhTiling);

} // namespace atanh_host
} // namespace ge

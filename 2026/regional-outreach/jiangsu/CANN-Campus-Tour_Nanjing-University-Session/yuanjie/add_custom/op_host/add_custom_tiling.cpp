/**
 * @file add_custom_tiling.cpp
 * @brief add_custom 算子 Host 侧 Tiling 实现
 *
 * 职责：
 *   1. 校验输入张量（2 个输入、2 维 [N2, N1]、float16）；
 *   2. 依据输入 shape 计算总元素个数 totalLen = N2 * N1；
 *   3. 依据目标 AI Core 数量做等分切分，计算每个核处理的数据长度
 *      perCoreLen（向上取整，保证不越界）；
 *   4. 填充 TilingData 供 Kernel 侧读取。
 */
#include "add_custom_tiling.h"

#include <vector>

#include "operator_list.h"
#include "register/op_defining.h"
#include "register/tensor_register.h"
#include "tiling.h"
#include "tiling/platform.h"
#include "tiling/utils/tiling_base.h"
#include "tiling/utils/tiling_log.h"

namespace {
constexpr int32_t kExpectedDim = 2;  // 本算子仅支持 2 维 [N2, N1]
constexpr int32_t kInputNum = 2;     // 输入张量个数（x, y）
}  // namespace

/// Host 侧 Tiling 入口：由算子框架在调度算子前调用
CANNOperatorStatus Tiling(AscendCL::TPipe *tp, TilingData *tilingData,
                          const std::vector<AscendCL::ACLTensorBase *> &inputTensors,
                          const std::vector<AscendCL::ACLTensorBase *> &outputTensors)
{
    (void)outputTensors;  // 输出 shape 与输入一致，无需单独计算

    // 1. 校验输入张量个数
    if (inputTensors.size() < static_cast<size_t>(kInputNum)) {
        TILING_LOG(TILING_ERROR_A, "add_custom requires 2 inputs, got %zu",
                   inputTensors.size());
        return FAILED;
    }

    const auto &xTensor = inputTensors[0];
    const auto &yTensor = inputTensors[1];

    // 2. 校验维度：必须为 2 维
    if (xTensor->GetDimCount() != kExpectedDim ||
        yTensor->GetDimCount() != kExpectedDim) {
        TILING_LOG(TILING_ERROR_A, "add_custom only supports 2D tensor [N2, N1]");
        return FAILED;
    }

    // 3. 校验两输入 shape 一致
    if (xTensor->GetShape(0) != yTensor->GetShape(0) ||
        xTensor->GetShape(1) != yTensor->GetShape(1)) {
        TILING_LOG(TILING_ERROR_A, "add_custom requires x and y to have identical shape");
        return FAILED;
    }

    // 4. 计算总元素个数 N2 * N1
    const int64_t n2 = xTensor->GetShape(0);
    const int64_t n1 = xTensor->GetShape(1);
    if (n2 <= 0 || n1 <= 0) {
        TILING_LOG(TILING_ERROR_A, "add_custom got invalid shape: [%ld, %ld]",
                   static_cast<long>(n2), static_cast<long>(n1));
        return FAILED;
    }
    const uint64_t totalLen = static_cast<uint64_t>(n2 * n1);

    // 5. 获取 AI Core 数量
    const uint32_t coreNum = tp->GetAICoreNum();
    if (coreNum == 0) {
        TILING_LOG(TILING_ERROR_A, "add_custom got invalid coreNum: 0");
        return FAILED;
    }

    // 6. 每个核处理的数据长度（向上取整）
    const uint64_t perCoreLen = (totalLen + coreNum - 1) / coreNum;
    if (perCoreLen > static_cast<uint64_t>(UINT32_MAX)) {
        TILING_LOG(TILING_ERROR_A, "add_custom perCoreLen overflow: %llu",
                   static_cast<unsigned long long>(perCoreLen));
        return FAILED;
    }

    // 7. 填充 TilingData
    tilingData->totalLen = totalLen;
    tilingData->coreNum = coreNum;
    tilingData->perCoreLen = static_cast<uint32_t>(perCoreLen);
    tilingData->reserved = 0;

    return SUCCESS;
}

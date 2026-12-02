/**
 * @file    add_custom.cpp
 * @brief   add_custom 算子 Host 侧实现
 *
 * 实现内容：
 *  1. InferShape：输出 z 与输入 x 形状相同（要求 x、y 形状一致）；
 *  2. ParseTiling：校验 Tiling 数据有效性；
 *  3. Tiling 计算：将总数据量切分到各 AI Core，并确定分块长度。
 */
#include "add_custom.h"

#include <cstdint>
#include <iostream>

#include "add_custom.tiling"
#include "register/op_def_registry.h"
#include "tiling/platform.h"
#include "tiling/tiling_base.h"
#include "tiling/tiling_data_container.h"

namespace ge {

Status AddCustomInferShape::Run()
{
  Tensor *out = GetContext()->GetOutputTensor(0);
  const Tensor *x = GetContext()->GetInputTensor(0);
  const Tensor *y = GetContext()->GetInputTensor(1);
  if (out == nullptr || x == nullptr || y == nullptr) {
    return ge::FAILURE;
  }
  const Shape *xShape = x->GetShape();
  const Shape *yShape = y->GetShape();
  if (xShape == nullptr || yShape == nullptr) {
    return ge::FAILURE;
  }
  // 逐元素加法要求 x、y 维度数与总元素数一致
  if (xShape->GetDimensionsNum() != yShape->GetDimensionsNum() ||
      xShape->GetOriginShapeSize() != yShape->GetOriginShapeSize()) {
    std::cout << "add_custom: input x and y shape must be equal" << std::endl;
    return ge::FAILURE;
  }
  // 输出 z 与输入 x 形状相同
  out->SetShapeEnum(*xShape);
  return ge::SUCCESS;
}

Status AddCustomParseTiling::Run()
{
  TilingData *tiling = GetContext()->GetTilingData();
  if (tiling == nullptr) {
    return ge::FAILURE;
  }
  optiling::AddCustomTilingData *tilingData = tiling->GetTilingData<optiling::AddCustomTilingData>();
  if (tilingData == nullptr || tilingData->blockNum <= 0 || tilingData->tileLength <= 0) {
    std::cout << "add_custom: invalid tiling data" << std::endl;
    return ge::FAILURE;
  }
  return ge::SUCCESS;
}

}  // namespace ge

void optiling::AddCustomTiling::Process(AscendC::TilingData *tiling)
{
  if (tiling == nullptr) {
    return;
  }
  optiling::AddCustomTilingData *tilingData = tiling->GetTilingData<optiling::AddCustomTilingData>();
  if (tilingData == nullptr) {
    return;
  }

  // 1. 获取输入张量总元素个数
  const ge::Tensor *x = tiling->GetInputTensor(0);
  if (x == nullptr || x->GetShape() == nullptr) {
    return;
  }
  const int64_t totalSize = x->GetShape()->GetOriginShapeSize();
  if (totalSize <= 0) {
    return;
  }

  // 2. 计算 Tiling 参数
  // 全部 AI Core 参与计算，每个 Core 负责一段连续元素区间：
  //   core k 处理 [k * baseLength + min(k, extraNum),
  //               k * baseLength + min(k, extraNum) + baseLength + (k < extraNum ? 1 : 0))
  const int64_t coreCnt = tiling->GetAIVectorCoreNum();
  const int64_t blockNum = (coreCnt > 0) ? coreCnt : 1;
  // 单次 tile 搬运 8192 个 float16 元素（16KB），
  // x/y/z 三个单缓冲共 48KB，远小于 256KB 的 UB 空间
  const int64_t tileLength = 8192;
  const int64_t baseLength = totalSize / blockNum;
  const int64_t extraNum = totalSize % blockNum;

  // 3. 写入 Tiling 数据（Kernel 侧通过 TilingData 反序列化读取）
  tilingData->totalSize = static_cast<int32_t>(totalSize);
  tilingData->blockNum = static_cast<int32_t>(blockNum);
  tilingData->baseLength = static_cast<int32_t>(baseLength);
  tilingData->extraNum = static_cast<int32_t>(extraNum);
  tilingData->tileLength = static_cast<int32_t>(tileLength);
}

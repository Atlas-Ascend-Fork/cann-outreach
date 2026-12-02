/**
 * @file atanh_tiling.cpp
 * @brief atanh 算子 tiling 实现
 *
 * tiling 参数（见 op_kernel/atanh_tiling.h）：
 *   - totalLen  = N4 * N3 * N2 * N1
 *   - blockLen  = ATANH_TILE_LEN（8192 个 fp16 元素）
 *   - blockCount = ceil(totalLen / blockLen)，末块不足一个 tile
 *   - blockDim  = min(blockCount, ATANH_MAX_CORE)，kernel 内按 coreIdx 轮询取块
 */
#include <algorithm>
#include <memory>

#include "kernel_operator.h"  // TPosition
#include "operator/common/common.h"
#include "operator/tiling_base.h"
#include "tiling/tiling_api.h"

#include "atanh_tiling.h"

namespace optiling {

int32_t AtanhTiling(const ge::CNodePtr &cnode, operator::TilingData *tiling, aclrtStream_t stream) {
  if (cnode == nullptr || tiling == nullptr) {
    return 1;
  }

  // 1. 初始化 AscendC tiling 上下文
  auto ascendcPlatform = std::make_shared<AscendCPlatform>();
  auto ascendcTiling = ascendcPlatform->GetPlatform<TilingASC>();
  if (ascendcTiling == nullptr) {
    GELOGE(0, "Atanh: GetPlatform<TilingASC> failed.");
    return 1;
  }
  ascendcTiling->InitTilingData(tiling);

  // 2. 声明 pipe 各 buffer 的大小（buffer id 与 kernel 端 GetBuffer 一致）
  const uint32_t inSize  = static_cast<uint32_t>(ATANH_TILE_LEN * sizeof(half));
  const uint32_t outSize = static_cast<uint32_t>(ATANH_TILE_LEN * sizeof(half));
  const uint32_t f32Size = static_cast<uint32_t>(ATANH_TILE_LEN * sizeof(float));
  ascendcTiling->SetBuffer<TPosition::MemType::GM>(1, inSize);
  ascendcTiling->SetBuffer<TPosition::MemType::GM>(2, outSize);
  ascendcTiling->SetBuffer<TPosition::MemType::UB>(1, inSize);
  ascendcTiling->SetBuffer<TPosition::MemType::UB>(2, outSize);
  ascendcTiling->SetBuffer<TPosition::MemType::UB>(3, f32Size);
  ascendcTiling->SetBuffer<TPosition::MemType::UB>(4, f32Size);
  ascendcTiling->SetBuffer<TPosition::MemType::UB>(5, sizeof(float));
  ascendcTiling->SetBuffer<TPosition::MemType::UB>(6, sizeof(float));

  // 3. 由输入 shape 计算 tiling 参数
  const auto inputs = operator::GetInputTensorsByCNode(cnode);
  if (inputs.size() != 1 || inputs[0] == nullptr) {
    GELOGE(0, "Atanh: cnode has no valid input tensor.");
    return 1;
  }
  int64_t totalLen = 1;
  for (int64_t dim : inputs[0]->GetDim()) {
    if (dim <= 0) {
      GELOGE(0, "Atanh: invalid dim %ld in tiling.", static_cast<long>(dim));
      return 1;
    }
    totalLen *= dim;
  }

  AtanhTilingData data;
  data.totalLen = static_cast<int32_t>(totalLen);
  data.blockLen = ATANH_TILE_LEN;
  data.blockCount = static_cast<int32_t>((totalLen + ATANH_TILE_LEN - 1) / ATANH_TILE_LEN);
  data.blockDim = std::min(data.blockCount, ATANH_MAX_CORE);

  tiling->SetTilingData(&data, sizeof(data));
  return 0;
}

}  // namespace optiling

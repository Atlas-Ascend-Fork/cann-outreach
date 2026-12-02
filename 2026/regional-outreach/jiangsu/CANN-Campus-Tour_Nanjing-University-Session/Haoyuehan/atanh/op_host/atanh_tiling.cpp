#include "atanh_tiling.h"

#include <cstring>
#include <new>
#include <vector>

#include "graph/utils/ge_utils.h"
#include "register/op_def_registry.h"
#include "register/tiling_base.h"
#include "tiling/platform/ascendc_platform.h"

namespace ge {

namespace {
constexpr int32_t DIM_NUM_4D = 4;
}

// atanh 算子 tiling 实现: 按元素总量对 AICore 均匀切分
class AtanhTilingImpl : public TilingBase {
 public:
  explicit AtanhTilingImpl(const char *name) : TilingBase(name) {}
  ~AtanhTilingImpl() override = default;

  Status GenTilingData(uint8_t *&tilingData, uint32_t &len) const override
  {
    // 1. 获取输入 shape
    const auto &xDesc = GetInputDesc(0);
    const auto &dims = xDesc.GetShape().GetDim();
    if (dims.size() != DIM_NUM_4D) {
      GELOGE(ge::PARAM_INVALID, "atanh tiling: 输入必须为 4 维");
      return ge::FAILED;
    }

    // 2. 元素总数 = N4 * N3 * N2 * N1
    uint64_t total = 1;
    for (int64_t d : dims) {
      total *= static_cast<uint64_t>(d);
    }
    if (total == 0 || total > 0xFFFFFFFFULL) {
      GELOGE(ge::PARAM_INVALID, "atanh tiling: 元素总数非法 (%llu)", static_cast<unsigned long long>(total));
      return ge::FAILED;
    }

    // 3. 按 AICore 数量均匀切分
    AtanhTiling tiling{};
    tiling.totalSize = static_cast<uint32_t>(total);
    tiling.coreCount = tiling::platform::AscendCPlatform::GetAICoreCount();
    if (tiling.coreCount == 0) {
      tiling.coreCount = 1;
    }
    tiling.perCoreSize = (tiling.totalSize + tiling.coreCount - 1) / tiling.coreCount;

    // 4. 序列化 tiling 数据传递给 Kernel
    len = sizeof(AtanhTiling);
    tilingData = new (std::nothrow) uint8_t[len];
    if (tilingData == nullptr) {
      GELOGE(ge::MEMORY_INVALID, "atanh tiling: 内存分配失败");
      return ge::FAILED;
    }
    std::memcpy(tilingData, &tiling, len);
    return ge::SUCCESS;
  }
};

// tiling 注册
static AtanhTilingImpl atanh_tiling("atanh");

}  // namespace ge

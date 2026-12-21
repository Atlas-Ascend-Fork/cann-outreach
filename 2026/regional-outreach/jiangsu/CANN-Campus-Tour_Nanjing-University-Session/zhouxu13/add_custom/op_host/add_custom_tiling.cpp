/**
 * add_custom 算子 Host 侧 tiling 计算
 *
 * 输入：x 的 Shape（[N2, N1]）、Kernel 可用核数（核内模式时可用）
 * 输出：AddCustomTilingData（totalEltCount、innerDimSize）
 *
 * 计算逻辑：
 *   totalEltCount = N2 * N1，z 与 x、y 同 Shape；
 *   单核单次搬运 BASE 块由 Kernel 侧常量 ADD_CUSTOM_BASE_ELTS 决定，
 *   Host 侧仅下发总元素数，尾块由 Kernel 侧处理。
 */
#include "add_custom_tiling.h"
#include "register/tilingfunc_base.h"
#include "register/op_kernel_fn.h"
#include "register/tiling_data.h"

namespace optiling {

BEGIN_ADD_CUSTOM_TILING_NS(AddCustomTilingFunc)

class AddCustomTilingImpl : public TilingFuncBase {
public:
    AddCustomTilingImpl() = default;

    // tiling 主入口：根据 Shape 计算 tiling 参数并写回
    void operator()(const TilingContext &context, TilingData &tilingData) const override
    {
        // 1. 获取输入 x 的 Shape（2 维 [N2, N1]）
        auto xShape = context.GetInputShape(0); // x
        uint64_t n2 = xShape.GetDim(0);
        uint64_t n1 = xShape.GetDim(1);

        // 2. 计算总元素数（x、y、z 同 Shape，逐元素加法）
        uint64_t totalEltCount = n2 * n1;

        // 3. 写回 tiling 参数
        tilingData.totalEltCount = totalEltCount;
        tilingData.innerDimSize = static_cast<uint32_t>(n1);
    }
};

END_ADD_CUSTOM_TILING_NS(AddCustomTilingFunc)

// tiling 函数注册
ADD_CUSTOM_TILING_FUNC_DEF(AddCustomTilingFunc)
ADD_CUSTOM_TILING_FUNC_CLASS(AddCustomTilingFunc, AddCustomTilingImpl);

} // namespace optiling

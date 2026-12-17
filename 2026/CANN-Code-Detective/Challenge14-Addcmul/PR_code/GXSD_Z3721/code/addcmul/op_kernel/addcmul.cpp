/*!
 * \file addcmul.cpp
 * \brief Addcmul 算子 kernel 入口
 *
 * tiling 标量按 __gm__ 指针只读一次：totalNum 在入口读入后传参，
 * 减少小张量上不必要的标量搬运。
 */

#include "addcmul.h"

enum class AddcmulTilingKey : uint32_t
{
    TILING_KEY_ADDCMUL_MODE_0 = 0,
    TILING_KEY_ADDCMUL_MODE_1 = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void addcmul(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(AddcmulTilingData);

    const __gm__ AddcmulTilingData* tilingData = reinterpret_cast<const __gm__ AddcmulTilingData*>(tiling);
    const int64_t totalNum = tilingData->totalNum;
    if (totalNum <= 0) {
        return;   // 空张量：无任何访存，直接返回
    }

    AscendC::InitSocState();
    if constexpr (schMode == static_cast<uint32_t>(AddcmulTilingKey::TILING_KEY_ADDCMUL_MODE_0)) {
        NsAddcmul::Addcmul<half> op;
        op.Init(input, x1, x2, y, tilingData, totalNum);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(AddcmulTilingKey::TILING_KEY_ADDCMUL_MODE_1)) {
        NsAddcmul::Addcmul<float> op;
        op.Init(input, x1, x2, y, tilingData, totalNum);
        op.Process();
    }
}

/*!
* \file addcmul.cpp
* \brief Addcmul 算子 kernel 入口
*/
#include "addcmul.h"

template <typename T>
__aicore__ inline void AddcmulLaunch(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
    const AddcmulTilingData* tilingData)
{
    NsAddcmul::Addcmul<T> op;
    op.Init(input, x1, x2, y, tilingData);
    op.Process();
}

// 唯一的内核入口：由 host 下发的 tilingKey 在运行期选择数据类型分支
__global__ __aicore__ void addcmul(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(AddcmulTilingData);
    GET_TILING_DATA_WITH_STRUCT(AddcmulTilingData, tilingData, tiling);
    if (TILING_KEY_IS(ADDCMUL_TPL_SCH_MODE_0)) {
        AddcmulLaunch<half>(input, x1, x2, y, &tilingData);
    } else if (TILING_KEY_IS(ADDCMUL_TPL_SCH_MODE_1)) {
        AddcmulLaunch<float>(input, x1, x2, y, &tilingData);
    } else if (TILING_KEY_IS(ADDCMUL_TPL_SCH_MODE_2)) {
        AddcmulLaunch<bfloat16_t>(input, x1, x2, y, &tilingData);
    }
}

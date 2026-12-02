/*!
 * \file atanh.cpp
 * \brief atanh 算子 kernel 入口
 *
 * 核函数名为算子类型名的下划线命名：Atanh -> atanh
 * 签名固定：输入 x、输出 y、workspace、tiling 四个 GM_ADDR
 */

#include "atanh.h"

template <typename DT_X>
__global__ __aicore__ void atanh(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(AtanhTilingData);
    GET_TILING_DATA_WITH_STRUCT(AtanhTilingData, tilingData, tiling);
    NsAtanh::Atanh<DT_X> op;
    op.Init(x, y, &tilingData);
    op.Process();
}

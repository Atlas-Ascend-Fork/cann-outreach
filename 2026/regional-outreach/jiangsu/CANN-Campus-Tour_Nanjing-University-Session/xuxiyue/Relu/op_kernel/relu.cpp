/*!
 * \file relu.cpp
 * \brief Relu 算子 Kernel 入口
 */

#include "relu.h"

/*!
 * \brief Relu 核函数入口
 *
 * 参数顺序必须为：输入、输出、workspace、tiling。
 */
extern "C" __global__ __aicore__ void relu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    // Relu 为纯 Vector 算子，仅由 AIV Core 执行
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    // 注册默认 TilingData 结构体，并解析 Host 侧传入的 Tiling 参数
    REGISTER_TILING_DEFAULT(ReluTilingData);
    GET_TILING_DATA(tilingData, tiling);

    NsRelu::Relu op;
    op.Init(x, y, &tilingData);
    op.Process();
}

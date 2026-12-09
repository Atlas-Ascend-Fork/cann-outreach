/*!
 * \file softmax.cpp
 * \brief Softmax 算子 kernel 入口
 */

/*
 * 与 tanh.cpp 的入口结构完全一致：取 tiling -> Init -> Process。
 * 唯一需要留意的是：这里没有像逐元素算子那样由 host 侧预先算好 blockLength，
 * 分核所需的 rowsPerCore / tilesPerCore 都来自 tiling，因为 softmax 的分核
 * 单位是“行”或“二维 tile”，不能简单按元素总数除核数。
 */
#include "softmax.h"

template <typename DT_X>
__global__ __aicore__ void softmax(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SoftmaxTilingData);
    GET_TILING_DATA_WITH_STRUCT(SoftmaxTilingData, tilingData, tiling);
    NsSoftmax::SoftmaxKernel<DT_X> op;
    op.Init(x, y, &tilingData);
    op.Process();
}
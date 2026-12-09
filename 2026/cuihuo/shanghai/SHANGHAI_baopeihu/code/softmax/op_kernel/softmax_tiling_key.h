/*!
 * \file softmax_tiling_key.h
 * \brief Tiling 模板参数定义（按输入 dtype 选择 kernel 实例）
 */

/*
 * 注意：这里只按 dtype 做模板分派，并没有把“末轴 / 非末轴”做成 tiling key。
 * 也就是说两种路径共享同一个模板实例，运行期靠 tilingData->innerSize 分流。
 * 这是有意的取舍：属性 dim 进不了 dtype 模板参数，若再按 dim 位置分裂 tilingKey
 * 会指数级增加编译实例数。
 *
 * 逐元素算子的 tiling_key 通常也只有 dtype 一个维度——它没有 dim 这种
 * 会改变算法结构的属性，因此模板维度天然更少。
 */
#ifndef __SOFTMAX_TILING_KEY_H__
#define __SOFTMAX_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(
    Softmax,
    ASCENDC_TPL_DATATYPE_DECL(DT_X, C_DT_FLOAT, C_DT_FLOAT16, C_DT_BF16));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_DATATYPE_SEL(DT_X, C_DT_FLOAT, C_DT_FLOAT16, C_DT_BF16)));

#endif
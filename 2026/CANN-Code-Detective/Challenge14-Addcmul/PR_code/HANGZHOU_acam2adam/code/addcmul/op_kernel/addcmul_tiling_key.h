/*!
* \file addcmul_tiling_key.h
* \brief Addcmul 算子 tiling key 定义
*/
#ifndef ADDCMUL_TILING_KEY_H
#define ADDCMUL_TILING_KEY_H

// kernel 模板分支编号：需与 addcmul.cpp 中内核分派逻辑保持一致
// MODE_0 -> Addcmul<half>        (float16)
// MODE_1 -> Addcmul<float>       (float32)
// MODE_2 -> Addcmul<bfloat16_t>  (bfloat16)
#define ADDCMUL_TPL_SCH_MODE_0 0U
#define ADDCMUL_TPL_SCH_MODE_1 1U
#define ADDCMUL_TPL_SCH_MODE_2 2U

// 将 schMode 编码为最终 tilingKey。本算子仅按 schMode 分发，直接映射即可。
#define GET_TPL_TILING_KEY(schMode) (static_cast<uint64_t>(schMode))

#endif // ADDCMUL_TILING_KEY_H

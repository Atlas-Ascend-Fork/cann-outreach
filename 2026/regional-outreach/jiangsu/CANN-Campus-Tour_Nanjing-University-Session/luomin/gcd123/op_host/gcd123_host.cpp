/**
 * gcd123_host.cpp —— gcd123 算子 Host 侧实现
 *
 * 功能: 提供算子注册、tiling、InferShape、InferDataType 等 Host 侧接口
 * 说明: 本文件编译为 libgcd123_host.so，供昇腾 AI CPU 运行时加载，
 *       在算子执行前调用 Tiling 函数计算 shape 广播等参数。
 */

#include "gcd123_tiling.h"
#include "register/tilingdata_base.h"
#include "optiling/register_op_tiling.h"
#include "acl/acl.h"
#include <cstring>

using namespace AscendC;

// ---- 算子注册宏 -------------------------------------------------------------
// 注册算子类型名称、输入输出数量、属性等
// 具体宏名称依 CANN 版本可能略有差异，此处使用常见形式
REGISTER_OPU_TYPE(gcd123, "Gcd123")

/**
 * gcd123 算子 InferShape 函数
 * @param self_shape   输入 self 的 shape
 * @param other_shape  输入 other 的 shape
 * @param out_shape    输出 out 的 shape（由框架填充）
 * @return 0 表示成功，非 0 表示失败
 */
extern "C" int32_t gcd123_infer_shape(
    const uint32_t self_shape[4],
    const uint32_t other_shape[4],
    uint32_t out_shape[4]
) {
    Gcd123Tiling tiling;
    if (gcd123_tiling_func(self_shape, other_shape, &tiling) != 0) {
        return -1;  // 广播失败
    }

    // 将广播后的 shape 写入输出
    for (int d = 0; d < 4; ++d) {
        out_shape[d] = tiling.outputShape[d];
    }
    return 0;
}

/**
 * gcd123 算子 InferDataType 函数
 * 输入输出均为 float16
 */
extern "C" void gcd123_infer_data_type(
    aclDataType* input_types,   // [self, other]
    aclDataType* output_types   // [out]
) {
    // 本算子输入输出均为 float16
    input_types[0] = ACL_DT_FLOAT16;   // self
    input_types[1] = ACL_DT_FLOAT16;   // other
    output_types[0] = ACL_DT_FLOAT16;  // out
}

/**
 * gcd123 算子 Tiling 函数（由框架调用）
 * @param self_shape   输入 self 的 shape
 * @param other_shape  输入 other 的 shape
 * @param tiling     输出 Tiling 参数
 * @return 0 表示成功，非 0 表示失败
 */
extern "C" int32_t gcd123_tiling(
    const uint32_t self_shape[4],
    const uint32_t other_shape[4],
    Gcd123Tiling* tiling
) {
    return gcd123_tiling_func(self_shape, other_shape, tiling);
}

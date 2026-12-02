/*!
 * \file relu.cpp
 * \brief Relu算子的kernel入口函数
 *
 * kernel入口按tiling模板参数schMode实例化（由tiling_key.h中的
 * ASCENDC_TPL_SEL声明的mode列表决定）。Relu当前仅支持float16，
 * 对应schMode = 0（RELU_TPL_SCH_MODE_0），实例化NsRelu::Relu<__half>。
 */

#include "relu.h"

// 定义Relu算子的tiling key枚举
enum class ReluTilingKey : uint32_t {
    TILING_KEY_RELU_FP16 = 0, // float16数据类型的tiling key
};

// Relu算子的kernel入口函数
// @param x: 输入张量x的GM地址（float16, ND, 4维）
// @param y: 输出张量y的GM地址（float16, ND, 4维，shape与x一致）
// @param workspace: 工作空间的GM地址（本算子不使用，为框架固定入参）
// @param tiling: tiling数据的GM地址，包含核切分与UB切分信息
template <uint32_t schMode>
__global__ __aicore__ void relu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    // 注册默认的tiling数据结构
    REGISTER_TILING_DEFAULT(ReluTilingData);
    // 从GM内存获取tiling数据
    GET_TILING_DATA_WITH_STRUCT(ReluTilingData, tilingData, tiling);

    // 根据tiling key(schMode)分发到对应数据类型的实现
    if constexpr (schMode == static_cast<uint32_t>(ReluTilingKey::TILING_KEY_RELU_FP16)) {
        NsRelu::Relu<__half> op; // 算子kernel实例
        op.Init(x, y, &tilingData); // 算子kernel实例初始化
        op.Process();              // 算子kernel实例执行
    }
}

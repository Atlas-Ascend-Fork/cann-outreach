/**
 * @file gcd123.h
 * @brief Gcd123 算子宿主侧（op_host）声明：4D 广播形状推导 + 数据类型推导。
 *
 * 接口以 CANN 8.x GE 自定义算子为例；如与所用 CANN 版本不一致，
 * 请对照《CANN 自定义算子开发指南》调整基类与注册宏。
 */
#ifndef OP_HOST_GCD123_H
#define OP_HOST_GCD123_H

#include <vector>

#include "graph/operator.h"
#include "register/common.h"
#include "register/kernel_tiling.h"

namespace ge {

class Gcd123 : public CustomOperator {
public:
    explicit Gcd123(const GraphManagerPtr &graph) : CustomOperator(graph) {}
    ~Gcd123() override = default;

    /** 4D 广播推导：out = broadcast(self, other) */
    ge::graphStatus InferShape(const ShapeTuple &shapeInputs, ShapeTuple &shapeOutputs) override;

    /** 类型推导：输入必须为 float16，输出 float16 */
    ge::graphStatus InferDataType(const TensorDataTypeTuple &dtypesInputs,
                                  TensorDataTypeTuple &dtypesOutputs) override;

private:
    /**
     * 4D 广播形状计算（逐维相等或为 1）。
     * @return false 表示输入不是 4D 或存在不可广播的维度
     */
    static bool Broadcast4D(const std::vector<int64_t> &a, const std::vector<int64_t> &b,
                            std::vector<int64_t> &c);
};

}  // namespace ge

#endif  // OP_HOST_GCD123_H

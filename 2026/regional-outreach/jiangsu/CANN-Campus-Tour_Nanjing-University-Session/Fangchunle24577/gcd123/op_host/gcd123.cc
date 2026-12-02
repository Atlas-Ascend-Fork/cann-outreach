/**
 * @file gcd123.cc
 * @brief Gcd123 算子宿主侧实现：4D 广播形状推导 + float16 类型推导 + 算子注册。
 *
 * 说明：
 *   - 内核所需的 12 个形状参数（s4..o1）由 GE 按算子定义
 *     op_host/gcd123.json 中 kernel.arg_list 的 source 描述，
 *     从输入/输出张量形状自动填充，无需在此手工 set。
 *   - 若所用 CANN 版本要求宿主侧显式填充内核参数，
 *     可在算子的 SetKernelArgs/GetOpKernelArgs 阶段按 arg_list 顺序填入
 *     self/other/out 的 4D 形状。
 */
#include "gcd123.h"

#include "graph/tensor.h"
#include "utils/logUtil.h"

namespace ge {

namespace {

std::vector<int64_t> ToVec(const ge::Shape &shape)
{
    std::vector<int64_t> dims;
    const auto &td = shape.GetTensorShape();
    for (const auto &d : td.GetDim()) {
        dims.push_back(d.GetValue());
    }
    return dims;
}

ge::Shape ToShape(const std::vector<int64_t> &dims)
{
    ge::TensorShape ts;
    for (const auto &d : dims) {
        ts.PushDim(d);
    }
    ge::Shape s;
    s.SetTensorShape(ts);
    return s;
}

}  // namespace

bool Gcd123::Broadcast4D(const std::vector<int64_t> &a, const std::vector<int64_t> &b,
                         std::vector<int64_t> &c)
{
    if (a.size() != 4 || b.size() != 4) {
        return false;
    }
    c.assign(4, 1);
    for (int i = 0; i < 4; ++i) {
        if (a[i] == b[i]) {
            c[i] = a[i];
        } else if (a[i] == 1) {
            c[i] = b[i];
        } else if (b[i] == 1) {
            c[i] = a[i];
        } else {
            return false;
        }
    }
    return true;
}

ge::graphStatus Gcd123::InferShape(const ShapeTuple &shapeInputs, ShapeTuple &shapeOutputs)
{
    if (shapeInputs.size() != 2 || shapeOutputs.size() != 1) {
        GELOGW("Gcd123: expect 2 inputs and 1 output, got %zu in / %zu out",
               shapeInputs.size(), shapeOutputs.size());
        return ge::GRAPH_FAILED;
    }
    const std::vector<int64_t> selfShape = ToVec(shapeInputs[0]);
    const std::vector<int64_t> otherShape = ToVec(shapeInputs[1]);

    std::vector<int64_t> outShape;
    if (!Broadcast4D(selfShape, otherShape, outShape)) {
        GELOGW("Gcd123: self and other are not broadcastable under 4D rules");
        return ge::GRAPH_FAILED;
    }

    shapeOutputs[0] = ToShape(outShape);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Gcd123::InferDataType(const TensorDataTypeTuple &dtypesInputs,
                                      TensorDataTypeTuple &dtypesOutputs)
{
    if (dtypesInputs.size() != 2 || dtypesOutputs.size() != 1) {
        return ge::GRAPH_FAILED;
    }
    if (dtypesInputs[0].GetDataTypeID() != ge::DT_FLOAT16 ||
        dtypesInputs[1].GetDataTypeID() != ge::DT_FLOAT16) {
        GELOGW("Gcd123: both inputs must be float16");
        return ge::GRAPH_FAILED;
    }
    dtypesOutputs[0] = TensorDataType(ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

// 自定义算子注册宏；如与所用 CANN 版本的注册 API 不一致，
// 请按《CANN 自定义算子开发指南》调整（类名与算子名保持一致）。
REGISTER_OPERATOR(Gcd123);

}  // namespace ge

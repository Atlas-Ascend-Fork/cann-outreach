/**
 * @file gcd123_def.cpp
 * @brief gcd123 算子定义与注册（Host 侧）。
 *
 * 使用 CANN 的 OptDef 机制描述算子的输入 / 输出、数据类型与格式，
 * 并实现 Shape / DataType / Format 推断与输入合法性检查，
 * 最终通过 DEF_OP 宏注册到 CANN 框架。
 *
 * 算子：Gcd123
 *   输入  self  : float16, ND, 4D
 *   输入  other : float16, ND, 4D
 *   输出  out   : float16, ND, 4D（self 与 other 广播后的形状）
 */
#include <vector>

#include "register/common.h"
#include "register/op_def.h"
#include "register/op_def_util.h"
#include "register/tensor.h"
#include "tiling/platform.h"

#include "gcd123_tiling.h"

namespace ge {

class Gcd123Def : public OptDef {
public:
    explicit Gcd123Def(const char *name) : OptDef(name)
    {
        // 输入 / 输出声明
        INPUTS = {
            MakeAttr("self").SetDataType({ge::DT_FLOAT16}).SetFormat({ge::FORMAT_ND}).Build(),
            MakeAttr("other").SetDataType({ge::DT_FLOAT16}).SetFormat({ge::FORMAT_ND}).Build()
        };
        OUTPUTS = {
            MakeAttr("out").SetDataType({ge::DT_FLOAT16}).SetFormat({ge::FORMAT_ND}).Build()
        };
    }

    /**
     * @brief Shape 推断：out = broadcast(self, other)，逐维取广播结果。
     */
    ge::graph::Status InferShape(ge::graph::LocalShapeInferrerContext *context) override
    {
        const std::vector<int64_t> &selfShape = context->GetInputShape(0);
        const std::vector<int64_t> &otherShape = context->GetInputShape(1);
        if (selfShape.size() != 4 || otherShape.size() != 4) {
            return ge::graph::STATUS_FAILED;
        }
        std::vector<int64_t> outShape;
        if (!gcd123::BroadcastShape4D(selfShape, otherShape, outShape)) {
            return ge::graph::STATUS_FAILED;
        }
        context->SetOutputShape(0, outShape);
        return ge::graph::STATUS_SUCCESS;
    }

    /**
     * @brief 数据类型推断：输出为 float16。
     */
    ge::graph::Status InferDataType(ge::graph::LocalDataTypeInferContext *context) override
    {
        context->SetOutputDataType(0, ge::DT_FLOAT16);
        return ge::graph::STATUS_SUCCESS;
    }

    /**
     * @brief 格式推断：输出为 ND。
     */
    ge::graph::Status InferFormat(ge::graph::LocalFormatInferContext *context) override
    {
        context->SetOutputFormat(0, ge::FORMAT_ND);
        return ge::graph::STATUS_SUCCESS;
    }

    /**
     * @brief 属性检查：本算子无自定义属性。
     */
    ge::graph::Status CheckAttr(ge::graph::LocalAttrCheckerContext *context) override
    {
        (void)context;
        return ge::graph::STATUS_SUCCESS;
    }

    /**
     * @brief 输入合法性检查：必须为 4 维，且 self / other 可广播。
     */
    ge::graph::Status CheckInput(ge::graph::LocalInputCheckerContext *context) override
    {
        const std::vector<int64_t> &selfShape = context->GetInputShape(0);
        const std::vector<int64_t> &otherShape = context->GetInputShape(1);
        if (selfShape.size() != 4 || otherShape.size() != 4) {
            return ge::graph::STATUS_FAILED;
        }
        std::vector<int64_t> outShape;
        if (!gcd123::BroadcastShape4D(selfShape, otherShape, outShape)) {
            return ge::graph::STATUS_FAILED;
        }
        return ge::graph::STATUS_SUCCESS;
    }
};

DEF_OP(Gcd123)
    .OpDef(Gcd123Def("Gcd123"))
    .InferShape(Gcd123Def::InferShape)
    .InferDataType(Gcd123Def::InferDataType)
    .InferFormat(Gcd123Def::InferFormat)
    .CheckAttr(Gcd123Def::CheckAttr)
    .CheckInput(Gcd123Def::CheckInput)
    .Build();

}  // namespace ge

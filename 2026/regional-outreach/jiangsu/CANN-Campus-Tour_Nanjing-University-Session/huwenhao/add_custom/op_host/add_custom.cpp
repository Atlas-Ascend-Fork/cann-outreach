/**
 * add_custom 算子 Host 侧实现
 *
 * 职责：
 *   1. 注册算子元信息（输入输出、Shape、dtype、format）；
 *   2. 实现 InferShape / InferDtype（2 维 [N2, N1]，float16，ND 透传）；
 *   3. 实现 Tiling（调用 AddCustomTilingCompute）；
 *   4. 组装 Kernel 入口参数并下发执行。
 *
 * 约束: x / y / z 均为 2 维张量, Shape 为 [N2, N1], 数据类型 float16, 数据格式 ND。
 */

#include "add_custom_tiling.h"

#include "register/op_registry.h"
#include "register/tiling_data.h"
#include "framework/ascend_cpp.h"

#include <vector>
#include <cstdint>

namespace AddCustom {

// 使用框架宏定义算子类，注册到算子仓库
class OpHostAddCustom : public OpHostImpl {
public:
    OpHostAddCustom() = default;
    ~OpHostAddCustom() override = default;

    // 算子原型：名称、输入输出、属性
    std::string OpName() const override { return "AddCustom"; }

    // InferShape：输出 z 与输入同形（2 维 [N2, N1]），且要求 x / y 同形
    ge::graphStatus InferShape(gert::InferShapeContext *context) const override
    {
        const gert::Shape *xShape = context->GetInputShape(0);
        const gert::Shape *yShape = context->GetInputShape(1);
        gert::Shape *zShape = context->GetOutputShape(0);

        if (xShape == nullptr || yShape == nullptr || zShape == nullptr) {
            return ge::GRAPH_FAILED;
        }
        // 本算子仅支持 2 维
        if (xShape->GetDimCount() != 2 || yShape->GetDimCount() != 2) {
            return ge::GRAPH_FAILED;
        }
        // x / y 必须同形
        if (xShape->GetDim(0) != yShape->GetDim(0) || xShape->GetDim(1) != yShape->GetDim(1)) {
            return ge::GRAPH_FAILED;
        }
        // 输出与输入同形
        zShape->SetDimCount(2);
        zShape->SetDim(0, xShape->GetDim(0));
        zShape->SetDim(1, xShape->GetDim(1));
        return ge::GRAPH_SUCCESS;
    }

    // InferDtype：输出 z 与输入同 dtype（float16），要求 x / y 同 dtype
    ge::graphStatus InferDtype(gert::InferDtypeContext *context) const override
    {
        ge::DataType xDtype = context->GetInputDtype(0);
        ge::DataType yDtype = context->GetInputDtype(1);
        ge::DataType *zDtype = context->GetOutputDtype(0);

        if (zDtype == nullptr) {
            return ge::GRAPH_FAILED;
        }
        // 本算子仅支持 float16
        if (xDtype != ge::DT_FLOAT16 || yDtype != ge::DT_FLOAT16) {
            return ge::GRAPH_FAILED;
        }
        *zDtype = ge::DT_FLOAT16;
        return ge::GRAPH_SUCCESS;
    }

    // InferFormat：ND 透传，要求输入输出均为 ND
    ge::graphStatus InferFormat(gert::InferFormatContext *context) const override
    {
        ge::Format xFormat = context->GetInputFormat(0);
        ge::Format yFormat = context->GetInputFormat(1);
        ge::Format *zFormat = context->GetOutputFormat(0);

        if (zFormat == nullptr) {
            return ge::GRAPH_FAILED;
        }
        // 本算子仅支持 ND
        if (xFormat != ge::FORMAT_ND || yFormat != ge::FORMAT_ND) {
            return ge::GRAPH_FAILED;
        }
        *zFormat = ge::FORMAT_ND;
        return ge::GRAPH_SUCCESS;
    }

    // Tiling：计算 totalLength / tileLength 并写入 tiling 参数区
    ge::graphStatus TilingFunc(gert::TilingContext *context) const override
    {
        const gert::StorageShape *xStorage = context->GetInputDesc(0) ? nullptr : nullptr;
        (void)xStorage;

        const gert::Shape *xShape = context->GetInputShape(0);
        if (xShape == nullptr || xShape->GetDimCount() != 2) {
            return ge::GRAPH_FAILED;
        }

        int64_t shape2D[2] = {xShape->GetDim(0), xShape->GetDim(1)};
        AddCustomTiling tiling;
        if (!AddCustomTilingCompute(shape2D, tiling)) {
            return ge::GRAPH_FAILED;
        }

        // 将 tiling 参数写入 tiling 参数区（Kernel 侧按 [0]=totalLength, [1]=tileLength 读取）
        gert::TilingData *tilingData = context->GetTilingData();
        if (tilingData == nullptr) {
            return ge::GRAPH_FAILED;
        }
        uint64_t *params = reinterpret_cast<uint64_t *>(tilingData->GetData());
        params[0] = tiling.totalLength;
        params[1] = tiling.tileLength;

        // 单核执行，无需设置 block 数（如后续扩展多核可在此设置）
        context->SetBlockDim(1);
        return ge::GRAPH_SUCCESS;
    }

    // 组装 Kernel 入口参数并下发
    ge::graphStatus OpFunc(gert::OpContext *context) const override
    {
        // 本算子无 workspace，tiling 参数区由 TilingFunc 写入
        const size_t inputXSize = context->GetInputSize(0);
        const size_t inputYSize = context->GetInputSize(1);
        const size_t outputZSize = context->GetOutputSize(0);

        // x / y / z 字节数必须一致（同形同 dtype）
        if (inputXSize != inputYSize || inputXSize != outputZSize) {
            return ge::GRAPH_FAILED;
        }

        // 通过框架接口下发 Kernel（具体调用方式依框架版本而定，此处给出标准封装）
        return AscendCppOpRun(context, "add_custom_kernel", {});
    }
};

// 注册算子：名称、创建函数
REGISTER_OPHOST_OP("AddCustom", [](std::shared_ptr<OpHostImpl> &op) {
    op = std::make_shared<OpHostAddCustom>();
});

} // namespace AddCustom
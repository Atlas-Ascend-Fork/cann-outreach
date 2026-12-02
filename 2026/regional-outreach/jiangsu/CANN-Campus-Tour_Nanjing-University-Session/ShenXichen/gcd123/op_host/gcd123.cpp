/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * All rights reserved.
 * This file is a part of the CANN Open Source Software.
 *
 * 文件功能:
 *   gcd123 算子 Host 侧实现。
 *     - 算子定义(Schema): 2 个输入 self/other, 1 个输出 out
 *     - Shape 推断: self 与 other 的 Shape 需满足 Broadcast 关系,
 *       输出 Shape 为 Broadcast 后的 Shape
 *     - 数据类型推断: 输入输出均为 float16
 *     - Tiling: 计算 Broadcast 后的形状、两个输入的有效步长与元素总数
 *
 * 算子规格:
 *   - Shape: 4 维 [N4, N3, N2, N1]
 *   - 数据类型: float16
 *   - 数据格式: ND
 */

#include "register/op_def_registry.h"

#include "gcd123_tiling.h"

namespace ge {

namespace {

constexpr int32_t kDims = gcd123::kDims;
constexpr int64_t kDimUnknown = -1;  // ge::Shape 中动态维表示

// 判断单个维度是否满足 Broadcast 关系, 并计算 Broadcast 后的维度值
bool BroadcastDim(int64_t dimA, int64_t dimB, int64_t &outDim)
{
    if (dimA == kDimUnknown && dimB == kDimUnknown) {
        outDim = kDimUnknown;
        return true;
    }
    if (dimA == kDimUnknown) {
        outDim = dimB;
        return true;
    }
    if (dimB == kDimUnknown) {
        outDim = dimA;
        return true;
    }
    if (dimA == dimB) {
        outDim = dimA;
        return true;
    }
    if (dimA == 1) {
        outDim = dimB;
        return true;
    }
    if (dimB == 1) {
        outDim = dimA;
        return true;
    }
    return false;
}

// 由 4 个维度值构造 te::Dim4
te::Dim4 MakeDim4(const int64_t *dim)
{
    te::Dim4 d;
    d.dim0 = static_cast<uint32_t>(dim[0]);
    d.dim1 = static_cast<uint32_t>(dim[1]);
    d.dim2 = static_cast<uint32_t>(dim[2]);
    d.dim3 = static_cast<uint32_t>(dim[3]);
    return d;
}

}  // namespace

// 算子定义
class Gcd123Impl : public OpDef {
public:
    explicit Gcd123Impl(const char *name) : OpDef(name)
    {
        AddInputArg("self", ArgType::NUMBER, Format::ND);
        AddInputArg("other", ArgType::NUMBER, Format::ND);
        AddOutputArg("out", ArgType::NUMBER, Format::ND);

        AddInferShapeFn(ShapeInferFunc(&Gcd123Impl::InferShape));
        AddInferDataTypeFn(DataTypeInferFunc(&Gcd123Impl::InferDataType));
    }

    // Shape 推断: 两输入均为 4 维, 对应维满足 Broadcast(相等或一方为 1),
    // 输出 Shape 为 Broadcast 后的 Shape
    Status InferShape(const ShapeTensorList &in_shape_list, ShapeTensorList *out_shape_list) const
    {
        if (in_shape_list.size() < static_cast<size_t>(2) || out_shape_list == nullptr) {
            return ge::GRAPH_FAILED;
        }
        const geShape &selfShape = in_shape_list[0];
        const geShape &otherShape = in_shape_list[1];
        if (selfShape.Dims() != kDims || otherShape.Dims() != kDims) {
            return ge::GRAPH_FAILED;
        }

        geShape outShape;
        for (int32_t i = 0; i < kDims; ++i) {
            int64_t outDim = 0;
            if (!BroadcastDim(selfShape.GetDim(i), otherShape.GetDim(i), outDim)) {
                return ge::GRAPH_FAILED;
            }
            (void)outShape.PushDim(outDim);
        }

        geShapeList output_shapes;
        output_shapes.push_back(outShape);
        *out_shape_list = geShapeTensorList(output_shapes);
        return ge::GRAPH_SUCCESS;
    }

    // 数据类型推断: 仅支持 float16, 输出与输入一致
    Status InferDataType(const ge::DataTypeList &in_type_list, ge::DataTypeList *out_type_list) const
    {
        if (in_type_list.size() < static_cast<size_t>(2) || out_type_list == nullptr) {
            return ge::GRAPH_FAILED;
        }
        for (size_t i = 0; i < in_type_list.size(); ++i) {
            if (in_type_list[i] != ge::DT_FLOAT16) {
                return ge::GRAPH_FAILED;
            }
        }
        out_type_list->clear();
        out_type_list->push_back(ge::DT_FLOAT16);
        return ge::GRAPH_SUCCESS;
    }
};
GE_IMPL_REGISTER_SCHEMA(Gcd123Impl("gcd123"));

// 算子 Tiling
class Gcd123Tiling : public Optiling {
public:
    Gcd123Tiling() {}
    ~Gcd123Tiling() {}

    Status SetTilingData(uint32_t workspaceSize, const ge::TensorList &inputs, const ge::TensorList &outputs,
                         uint64_t tilingKey, uint32_t coreNum, TilingData *tilingData) final
    {
        (void)workspaceSize;
        (void)tilingKey;
        (void)coreNum;
        if (inputs.size() < static_cast<size_t>(2) || outputs.size() < static_cast<size_t>(1) ||
            tilingData == nullptr || tilingData->tilingData == nullptr) {
            return ge::GRAPH_FAILED;
        }

        const geShape &selfShape = inputs[0].GetShape();
        const geShape &otherShape = inputs[1].GetShape();
        const geShape &outShape = outputs[0].GetShape();
        if (selfShape.Dims() != kDims || otherShape.Dims() != kDims || outShape.Dims() != kDims) {
            return ge::GRAPH_FAILED;
        }

        auto *tiling = static_cast<gcd123::Gcd123TilingData *>(tilingData->tilingData);

        int64_t selfDim[kDims];
        int64_t otherDim[kDims];
        int64_t outDim[kDims];
        for (int32_t i = 0; i < kDims; ++i) {
            selfDim[i] = selfShape.GetDim(i);
            otherDim[i] = otherShape.GetDim(i);
            outDim[i] = outShape.GetDim(i);
            if (selfDim[i] < 0 || otherDim[i] < 0 || outDim[i] < 0) {
                // 本算子在 Tiling 阶段要求静态 Shape
                return ge::GRAPH_FAILED;
            }
        }

        // 校验输出 Shape 与两输入 Broadcast 结果一致
        for (int32_t i = 0; i < kDims; ++i) {
            if (selfDim[i] != outDim[i] && selfDim[i] != 1) {
                return ge::GRAPH_FAILED;
            }
            if (otherDim[i] != outDim[i] && otherDim[i] != 1) {
                return ge::GRAPH_FAILED;
            }
        }

        // 填充 Shape
        tiling->selfShape = MakeDim4(selfDim);
        tiling->otherShape = MakeDim4(otherDim);
        tiling->outShape = MakeDim4(outDim);

        // 元素总数(防 uint32 溢出)
        uint64_t selfTotal = 1;
        uint64_t otherTotal = 1;
        uint64_t outTotal = 1;
        for (int32_t i = 0; i < kDims; ++i) {
            selfTotal *= static_cast<uint64_t>(selfDim[i]);
            otherTotal *= static_cast<uint64_t>(otherDim[i]);
            outTotal *= static_cast<uint64_t>(outDim[i]);
        }
        if (outTotal > static_cast<uint64_t>(UINT32_MAX)) {
            return ge::GRAPH_FAILED;
        }
        tiling->selfTotal = static_cast<uint32_t>(selfTotal);
        tiling->otherTotal = static_cast<uint32_t>(otherTotal);
        tiling->outTotal = static_cast<uint32_t>(outTotal);

        // 计算有效步长: 广播维(尺寸为 1)步长为 0, 其余维为输入自身内存布局中的步长
        uint64_t selfStride[kDims];
        uint64_t otherStride[kDims];
        selfStride[kDims - 1] = (selfDim[kDims - 1] == 1) ? 0 : 1;
        otherStride[kDims - 1] = (otherDim[kDims - 1] == 1) ? 0 : 1;
        for (int32_t i = kDims - 2; i >= 0; --i) {
            selfStride[i] = (selfDim[i] == 1) ? 0 : selfStride[i + 1] * static_cast<uint64_t>(selfDim[i + 1]);
            otherStride[i] = (otherDim[i] == 1) ? 0 : otherStride[i + 1] * static_cast<uint64_t>(otherDim[i + 1]);
        }
        for (int32_t i = 0; i < kDims; ++i) {
            tiling->selfStride[i] = static_cast<uint32_t>(selfStride[i]);
            tiling->otherStride[i] = static_cast<uint32_t>(otherStride[i]);
        }

        return ge::GRAPH_SUCCESS;
    }
};
GE_IMPL_REGISTER_OP_GCD123(Gcd123Tiling());

}  // namespace ge

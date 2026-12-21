/**
 * add_custom_host.cpp
 * add_custom 算子 Host 侧实现：
 *   - 算子原型注册（op init / infer shape / infer dtype）
 *   - Tiling 函数（按核数与单核容量切分 2 维张量）
 *   - AI CPU 回退实现（CPU 上执行 z = x + y）
 *
 * 数学公式：z = x + y
 * 输入/输出均为 2 维张量 [N2, N1]，float16，ND 格式。
 */
#include "add_custom_tiling.h"
#include "register/op_def_runtime.h"
#include "register/op_kernel.h"
#include "platform/common_register.h"
#include "acl/acl.h"
#include "aicpu_kernel.h"

#include <algorithm>
#include <cstring>
#include <vector>

using namespace ge;
using namespace optiling;
using namespace Register;

namespace add_custom {

constexpr int64_t ADD_CUSTOM_DIM = 2;      // x/y/z 均为 2 维
constexpr int64_t ADD_CUSTOM_INPUT_NUM = 2; // 输入：x, y
constexpr int64_t ADD_CUSTOM_OUTPUT_NUM = 1; // 输出：z

namespace {

// 注册宏辅助：把算子原型、Tiling 与实现类关联起来。
struct AddCustomTilingKey {
    static constexpr uint64_t value = 0;
};

} // namespace

// ------------------------------ Shape/DataType 推导 ------------------------------

// 输入：0=x(float16, 2D), 1=y(float16, 2D)；输出：0=z(float16, 2D)。
class AddCustomProto : public OpDef {
public:
    AddCustomProto()
        : OpDef("AddCustom",
                 OpDef::BuildOp()
                     .Input("x", kHostTensor, DT_FLOAT16)
                     .Input("y", kHostTensor, DT_FLOAT16)
                     .Output("z", kHostTensor, DT_FLOAT16)
                     .InputDesc("x", OpDef::BuildTensorDesc().SetShapeType(SHARD_DIM).SetFormat(FMT_ND).SetDataType(DT_FLOAT16))
                     .InputDesc("y", OpDef::BuildTensorDesc().SetShapeType(SHARD_DIM).SetFormat(FMT_ND).SetDataType(DT_FLOAT16)
)
                     .OutputDesc("z", OpDef::BuildTensorDesc().SetShapeType(SHARD_DIM).SetFormat(FMT_ND).SetDataType(DT_FLOAT16)
)
                     .SetMinInputNum(ADD_CUSTOM_INPUT_NUM)
                     .SetMaxInputNum(ADD_CUSTOM_INPUT_NUM)
                     .SetMinOutputNum(ADD_CUSTOM_OUTPUT_NUM)
                     .SetMaxOutputNum(ADD_CUSTOM_OUTPUT_NUM)
                     .Build())
    {
    }

    // Shape 推导：z 与 x 相同；要求 x、y 同 Shape。
    graphStatus InferShape(InferShapeContext *context) const override {
        auto *xShape = context->GetInputShape(0);
        auto *yShape = context->GetInputShape(1);
        auto *zShape = context->GetOutputShape(0);
        if (xShape == nullptr || yShape == nullptr || zShape == nullptr) {
            return GRAPH_FAILED;
        }
        if (xShape->GetDimNum() != ADD_CUSTOM_DIM || yShape->GetDimNum() != ADD_CUSTOM_DIM) {
            return GRAPH_FAILED; // 仅支持 2 维 [N2, N1]
        }
        if (xShape->GetShapeSize() != yShape->GetShapeSize()) {
            return GRAPH_FAILED; // x、y Shape 必须一致
        }
        std::memcpy(zShape->GetShape(), xShape->GetShape(), sizeof(int64_t) * ADD_CUSTOM_DIM);
        zShape->SetShapeSize(xShape->GetShapeSize());
        return GRAPH_SUCCESS;
    }

    // DataType 推导：输出与输入一致，均为 float16。
    graphStatus InferDataType(InferDataTypeContext *context) const override {
        context->SetOutputDataType(0, context->GetInputDataType(0));
        return GRAPH_SUCCESS;
    }
};

REGISTER_OP(AddCustom, AddCustomProto);

// ------------------------------ Tiling 函数 ------------------------------

// 单核容量按 64KB（half 为 2 字节）估算：32K 个元素；总元素数不足则单核一次完成。
graphStatus AddCustomTilingFunc(const TilingParams &tilingIn, TilingParams &tilingOut) {
    auto *xDesc = tilingIn.GetInputDesc("x");
    auto *yDesc = tilingIn.GetInputDesc("y");
    if (xDesc == nullptr || yDesc == nullptr) {
        return GRAPH_FAILED;
    }
    if (xDesc->GetShapeSize() != yDesc->GetShapeSize()) {
        return GRAPH_FAILED; // x、y Shape 必须一致
    }

    uint64_t totalElems = xDesc->GetShapeSize(); // N2 * N1

    // 单核单次处理上限，按 L1 容量 64KB 估算，且对齐到 8 元素（half 对齐）。
    uint32_t blockSize = ADD_CUSTOM_MAX_ELEMS_PER_CORE;
    uint32_t coreNum = platform::GetCoreNum();
    if (coreNum == 0) {
        coreNum = 1;
    }

    AddCustomTiling tiling{};
    tiling.totalElems = static_cast<uint32_t>(totalElems);
    tiling.coreNum = coreNum;

    // 优先按元素数切分；若总量小，按核数均分避免空转核。
    uint32_t elemsPerCore = (tiling.totalElems + coreNum - 1) / coreNum;
    uint32_t realBlock = std::min(blockSize, elemsPerCore);
    realBlock = (realBlock + 7) & ~7u; // 8 元素对齐
    if (realBlock == 0) {
        realBlock = 8;
    }
    tiling.blockSize = realBlock;
    tiling.loopCount = (tiling.totalElems + realBlock - 1) / realBlock;
    tiling.actualElems = tiling.totalElems;

    tilingOut.SetTilingData(reinterpret_cast<char *>(&tiling), sizeof(AddCustomTiling));
    return GRAPH_SUCCESS;
}

REGISTER_TILING(AddCustom, AddCustomTilingFunc, AddCustomTilingKey::value);

// ------------------------------ AI CPU 回退实现 ------------------------------

// 在 AI CPU 上执行 z = x + y（float16）。用于无 NPU 或 CPU 回退场景。
class AddCustomCpuKernel : public AicpuOpKernel {
public:
    AddCustomCpuKernel() = default;
    ~AddCustomCpuKernel() override = default;

    AicpuStatus Init(const AicpuOpContext &ctx) override {
        // CPU 实现无额外状态，直接成功。
        return AICPU_OK;
    }

    AicpuStatus Process(const AicpuOpContext &ctx) override {
        auto *x = ctx.GetInputAddress(0);
        auto *y = ctx.GetInputAddress(1);
        auto *z = ctx.GetOutputAddress(0);
        auto *xDesc = ctx.GetInputDesc(0);
        auto *yDesc = ctx.GetInputDesc(1);
        if (x == nullptr || y == nullptr || z == nullptr || xDesc == nullptr || yDesc == nullptr) {
            return AICPU_ERR;
        }
        if (xDesc->GetShapeSize() != yDesc->GetShapeSize()) {
            return AICPU_ERR; // Shape 不一致
        }
        uint64_t elems = xDesc->GetShapeSize();
        auto *xHalf = static_cast<aclHalf *>(x);
        auto *yHalf = static_cast<aclHalf *>(y);
        auto *zHalf = static_cast<aclHalf *>(z);
        for (uint64_t i = 0; i < elems; ++i) {
            zHalf[i] = xHalf[i] + yHalf[i];
        }
        return AICPU_OK;
    }
};

REGISTER_AICPU_KERNEL(AddCustom, AddCustomCpuKernel);

} // namespace add_custom
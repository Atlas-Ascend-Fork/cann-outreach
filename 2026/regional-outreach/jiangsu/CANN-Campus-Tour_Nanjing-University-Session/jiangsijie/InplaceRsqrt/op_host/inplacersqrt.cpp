/**
 * @file inplacersqrt.cpp
 * @brief InplaceRsqrt 算子 Host 侧实现 (CANN 工程化算子开发):
 *
 *   1. 算子原型注册 (OpDef): 单输入单输出, 输入输出同名 (self), 即 in-place 算子;
 *   2. Shape / DataType 推导: 输出 shape、dtype 与输入完全一致;
 *   3. Tiling 函数 (TilingFunc): 根据输入 4D shape 计算多核切分与 tile 参数。
 *
 * 算子约束:
 *   - shape: 4 维, 如 [N4, N3, N2, N1];
 *   - dtype: float16 (DT_FLOAT16);
 *   - format: ND;
 *   - 总元素个数需满足 totalLength % (NUM_BLOCKS * BUFFER_NUM * ALIGN_LEN) == 0,
 *     即 totalLength 是 128 的整数倍, 保证每核数据量可整除切分且对齐。
 */

#include <cstddef>
#include <cstdint>

#include "register/op_def_registry.h"
#include "inplacersqrt_tiling.h"

namespace optiling {

// Tiling 函数: 由框架在算子编译期/调度期调用, 计算结果写入 TilingData 并传递给 Kernel
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // ---------- 1. 获取输入 shape (单输入, 4D ND) ----------
    const gert::Shape *inputShape = context->GetInputShape(0);
    if (inputShape == nullptr || inputShape->GetDimNum() != 4) {
        return ge::GRAPH_FAILED;  // 仅支持 4 维 shape
    }

    const uint32_t totalLength = static_cast<uint32_t>(inputShape->GetShapeSize());
    if (totalLength == 0) {
        return ge::GRAPH_FAILED;  // 空张量
    }
    // 数据总量约束: 必须能被 NUM_BLOCKS * BUFFER_NUM * ALIGN_LEN (= 128 个 half 元素) 整除,
    // 以保证每核数据量 blockLength = totalLength / NUM_BLOCKS 可被
    // tileNum * BUFFER_NUM 整除, 且 tileLength 为 ALIGN_LEN 的整数倍。
    const uint32_t alignUnit = inplacersqrt::NUM_BLOCKS * inplacersqrt::BUFFER_NUM * inplacersqrt::ALIGN_LEN;
    if (totalLength % alignUnit != 0) {
        return ge::GRAPH_FAILED;
    }

    // ---------- 2. 配置执行核数 (Vector-only, 无 Cube) ----------
    context->SetSimdNumBlocks(inplacersqrt::NUM_BLOCKS);

    // ---------- 3. 计算 tile 参数并写入 TilingData ----------
    InplaceRsqrtTilingData *tiling = context->GetTilingData<InplaceRsqrtTilingData>();
    for (uint32_t i = 0; i < 4; ++i) {
        tiling->shape[i] = static_cast<uint32_t>(inputShape->GetDim(i));
    }
    tiling->totalLength = totalLength;

    const uint32_t blockLength = totalLength / inplacersqrt::NUM_BLOCKS;  // 每核元素数

    // 选择 tileNum, 使 tileLength = blockLength / (tileNum * BUFFER_NUM) 满足:
    //   (a) 整除;  (b) tileLength 为 ALIGN_LEN 的整数倍;  (c) tileLength <= BASE_TILE_LEN。
    // 从 tileNum = 1 开始升序搜索, 取首个满足条件者 => tileLength 尽可能大 (减少流水次数)。
    // 存在性: 由约束 totalLength % 128 == 0 可知 blockLength 是 16 的倍数,
    // 取 tileNum = blockLength / 16 时 tileLength = 8 恒满足条件, 故循环必然有解。
    uint32_t tileNum = 0;
    uint32_t tileLength = 0;
    for (uint32_t n = 1; n * inplacersqrt::BUFFER_NUM * inplacersqrt::ALIGN_LEN <= blockLength; ++n) {
        if (blockLength % (n * inplacersqrt::BUFFER_NUM) != 0) {
            continue;
        }
        const uint32_t t = blockLength / (n * inplacersqrt::BUFFER_NUM);
        if (t % inplacersqrt::ALIGN_LEN == 0 && t <= inplacersqrt::BASE_TILE_LEN) {
            tileNum = n;
            tileLength = t;
            break;
        }
    }
    if (tileNum == 0) {
        return ge::GRAPH_FAILED;  // 理论上不可达 (见上方存在性说明), 兜底保护
    }
    tiling->tileNum = tileNum;
    tiling->tileLength = tileLength;

    // ---------- 4. 本算子无额外 workspace ----------
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

// Shape 推导: in-place 算子, 输出 shape == 输入 shape
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *selfShape = context->GetInputShape(0);
    gert::Shape *selfRefShape = context->GetOutputShape(0);
    *selfRefShape = *selfShape;
    return GRAPH_SUCCESS;
}

// DataType 推导: in-place 算子, 输出 dtype == 输入 dtype (float16)
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto selfType = context->GetInputDataType(0);
    context->SetOutputDataType(0, selfType);
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

// 算子原型定义与注册
class InplaceRsqrt : public OpDef {
public:
    explicit InplaceRsqrt(const char *name) : OpDef(name)
    {
        // 输入输出同名 (self) => in-place 算子;
        // 框架生成 Kernel 入口时, 输出参数自动加 _ref 后缀: (self, self_ref, workspace, tiling)
        this->Input("self").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("self").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        // ASCENDC_SOC_NAME 由 CMake 依据 ASCEND_SOC_SERIES 注入 (见根 CMakeLists.txt)
        this->AICore().SetTiling(optiling::TilingFunc).AddConfig(ASCENDC_SOC_NAME);
    }
};

OP_ADD(InplaceRsqrt);

}  // namespace ops

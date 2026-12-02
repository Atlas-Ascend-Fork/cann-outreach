// AddCustom Host 侧实现
// 包含：算子原型注册（OpDef）、shape/数据类型推导、Tiling 实现
#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

constexpr uint32_t COPY_ALIGN = 16;        // DataCopy 要求 32 字节对齐，即 16 个 half 元素
constexpr uint32_t TILE_LENGTH_MAX = 4096; // 单 tile 最大元素数（8KB/张量，3 个队列 x 双缓冲共 48KB，远小于 UB 容量）

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 输入总元素个数（2D [N2, N1] 展平）
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();

    // 获取芯片 AIV（向量）核数量
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    int32_t coreNum = platform.GetCoreNumAiv();
    if (coreNum <= 0) {
        coreNum = 1;
    }

    uint32_t blockNum = 1;
    uint32_t lengthPerCore = 0;
    uint32_t tileLength = 0;
    uint32_t tileNum = 1;

    if (totalLength > 0) {
        // 启动核数：不超过芯片核数，且保证每核至少处理一个 32B 对齐的数据块
        uint32_t blockNumMax = totalLength / COPY_ALIGN;
        if (blockNumMax > static_cast<uint32_t>(coreNum)) {
            blockNumMax = static_cast<uint32_t>(coreNum);
        }
        blockNum = (blockNumMax == 0) ? 1 : blockNumMax;

        // 每核数据量：均分后向上取整到 16 的倍数（保证各核起始地址 32B 对齐）
        lengthPerCore = (totalLength + blockNum - 1) / blockNum;
        lengthPerCore = (lengthPerCore + COPY_ALIGN - 1) / COPY_ALIGN * COPY_ALIGN;
        if (lengthPerCore == 0) {
            lengthPerCore = COPY_ALIGN;
        }

        // tile 大小：不超过 TILE_LENGTH_MAX，保证 UB 占用有界
        tileLength = (lengthPerCore < TILE_LENGTH_MAX) ? lengthPerCore : TILE_LENGTH_MAX;
        // 每核数据量再向上取整到 tile 大小的整数倍，保证 tileNum 精确
        // （多出的容量无害：kernel 按 coreSize = min(lengthPerCore, 剩余数据) 处理）
        lengthPerCore = (lengthPerCore + tileLength - 1) / tileLength * tileLength;
        tileNum = lengthPerCore / tileLength;
        if (tileNum == 0) {
            tileNum = 1;
        }
    }

    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->lengthPerCore = lengthPerCore;
    tiling->tileLength = tileLength;
    tiling->tileNum = tileNum;

    // 配置启动核数
    context->SetBlockDim(blockNum);

    // 本算子无需额外 workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
// 输出 shape 与输入 shape 一致（要求 x、y 同 shape）
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");  // 与 CMake 的 ASCEND_SOC_SERIES 保持一致
    }
};

OP_ADD(AddCustom);
}  // namespace ops

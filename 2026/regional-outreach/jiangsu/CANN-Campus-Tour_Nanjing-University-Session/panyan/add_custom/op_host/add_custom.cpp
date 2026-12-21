/**
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 *
 * add_custom 算子 Host 侧实现 —— CANN 8.x / Ascend C
 *
 * 包含三部分:
 *   1) 算子原型注册(入口): 声明输入 / 输出及其 dtype / format, 关联 InferShape 与 Tiling
 *   2) shape 推导: 输出 z 的 shape = 输入 x 的 shape(逐元素加法, 输出与输入同形)
 *   3) Tiling 实现: 逐核计算 offset / blockLength / tileNum / lastTileLength,
 *      序列化保存到 tiling buffer, 并设置 BlockDim / TilingKey / workspace
 *
 * 算子: z = x + y, x / y / z 均为 float16, ND, shape [N2, N1]
 */

#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "add_custom_tiling.h"

// ---------------------------------------------------------------------------
// 3) Tiling 实现
// ---------------------------------------------------------------------------
namespace optiling {
constexpr uint32_t BLOCK_DIM = 8;   // 使用的 AI Core 数(核间并行度)
constexpr uint32_t TILE_NUM = 8;    // 每个核上的主块个数(核内并行度)
constexpr uint32_t BLOCK_SIZE = 32; // 一个 datablock 的字节数(搬运 / 计算对齐单位)
constexpr uint32_t SIZE_OF_HALF = 2;
// 一个 datablock 包含的 half 元素个数 = 32B / 2B = 16
constexpr uint32_t ALIGN_NUM = BLOCK_SIZE / SIZE_OF_HALF;
// tiling 数组最大长度(与 SetBlockDim 一致)
constexpr uint32_t MAX_BLOCK_NUM = BLOCK_DIM;

// 向上对齐到 alignment 的整数倍
static inline uint32_t AlignUp(uint32_t value, uint32_t alignment)
{
    return ((value + alignment - 1) / alignment) * alignment;
}

// 对单个核的数据量 blockLength, 计算主块数 tileNum 与尾块长度 lastTileLength:
//   blockLength 小于一个主块 -> 只有尾块(对齐到 datablock);
//   恰好被主块均分 -> 无尾块; 否则剩余部分为尾块。
static inline void CalcTileParams(uint32_t blockLength, uint32_t tileLength, uint32_t &tileNum,
                                 uint32_t &lastTileLength)
{
    const uint32_t tileNumFull = blockLength / tileLength;
    if (tileNumFull == 0) {
        tileNum = 0;
        lastTileLength = AlignUp(blockLength, ALIGN_NUM);
    } else if ((blockLength / ALIGN_NUM) % (tileLength / ALIGN_NUM) == 0) {
        tileNum = tileNumFull;
        lastTileLength = 0;
    } else {
        tileNum = tileNumFull;
        lastTileLength = blockLength - tileNumFull * tileLength;
    }
}

// Tiling 函数: 获取输入 shape -> 逐核计算切分参数 -> 序列化保存 -> 设置 BlockDim / TilingKey
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    AddCustomTilingData tiling;
    // 输入 x 的总元素个数(2 维 [N2, N1] -> N2 * N1)
    uint32_t totalLength = context->GetInputTensor(0)->GetShapeSize();

    // ---- 核间切分: 先 datablock 对齐, 再尽量均分到 BLOCK_DIM 个核 ----
    // 不能整除时, 前 formerNum 个核各多算一个 datablock(大块核), 其余为小块核(尾核)
    const uint32_t totalLengthAligned = AlignUp(totalLength, ALIGN_NUM);
    const uint32_t formerNum = (totalLengthAligned / ALIGN_NUM) % BLOCK_DIM;
    const uint32_t formerLength = AlignUp(totalLengthAligned / BLOCK_DIM, ALIGN_NUM);     // 大块核数据量
    const uint32_t tailLength = (totalLengthAligned / BLOCK_DIM / ALIGN_NUM) * ALIGN_NUM; // 小块核数据量
    const uint32_t tileLength = TILE_NUM * ALIGN_NUM;                                    // 主块长度

    // ---- 逐核计算 offset / blockLength / tileNum / lastTileLength ----
    uint32_t offset = 0;
    for (uint32_t i = 0; i < BLOCK_DIM; i++) {
        uint32_t blockLength;
        if (i < formerNum) {
            blockLength = formerLength; // 大块核
        } else {
            blockLength = tailLength;   // 小块核(尾核)
            // 小块核数据量可能为 0(总数据不足 BLOCK_DIM 个 datablock 时), 此时该核不处理数据
        }
        uint32_t tileNum = 0;
        uint32_t lastTileLength = 0;
        if (blockLength > 0) {
            CalcTileParams(blockLength, tileLength, tileNum, lastTileLength);
        }
        tiling.set_offset(i, offset);
        tiling.set_blockLength(i, blockLength);
        tiling.set_tileNum(i, tileNum);
        tiling.set_lastTileLength(i, lastTileLength);
        offset += blockLength;
    }

    // ---- 序列化 tiling 数据到 tiling buffer ----
    tiling.set_totalLength(totalLength);
    tiling.set_blockDim(BLOCK_DIM);
    tiling.set_alignNum(ALIGN_NUM);
    tiling.set_tileLength(tileLength);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    // ---- 设置执行核数与 TilingKey ----
    context->SetBlockDim(BLOCK_DIM);
    context->SetTilingKey(1);

    // 本算子不使用额外 workspace, 大小为 0
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

// ---------------------------------------------------------------------------
// 2) shape 推导: 输出 z 的 shape 等于输入 x 的 shape
// ---------------------------------------------------------------------------
namespace {
ge::graphStatus InferShape(ge::InferContext *context)
{
    ge::Shape xShape = context->GetInputShape(0);
    context->SetOutputShape(0, xShape);
    return ge::GRAPH_SUCCESS;
}
}  // namespace

// ---------------------------------------------------------------------------
// 1) 算子原型注册(入口函数)
// ---------------------------------------------------------------------------
namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 输入 x: 必选, float16, ND
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        // 输入 y: 必选, float16, ND
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        // 输出 z: 必选, float16, ND
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        // 关联 shape 推导函数
        this->SetInferShape(InferShape);

        // 关联 Tiling 函数
        this->AICore().SetTiling(optiling::TilingFunc);

        // 注册算子支持的 AI 处理器型号(请替换为实际型号, 如 ascend910b / ascend910 / ascend310p3)
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(AddCustom);
}  // namespace ops
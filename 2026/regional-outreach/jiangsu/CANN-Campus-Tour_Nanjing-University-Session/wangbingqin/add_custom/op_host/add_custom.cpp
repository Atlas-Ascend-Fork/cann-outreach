/*
 * Copyright (c) 2026 CANN Outreach Contributors
 *
 * add_custom 算子 Host 侧实现：
 *   1. optiling::TilingFunc  —— 64 位长度/偏移防溢出校验、多核负载均衡分核与 UB Tile 切分
 *   2. ge::InferShape        —— 2D 张量形状校验与输出 Shape 推导
 *   3. ge::InferDataType     —— float16 输出数据类型推导
 *   4. ops::AddCustom        —— OpDef 算子原型与目标芯片注册
 */
#include <limits>
#include "add_custom_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

constexpr uint32_t BLOCK_SIZE_BYTES = 32;
constexpr uint32_t FP16_BYTES       = 2;
constexpr uint32_t ALIGN_ELEMS      = BLOCK_SIZE_BYTES / FP16_BYTES; // 16 个 float16 = 32B
constexpr uint32_t VECTOR_REPEAT    = 128;                           // 128 个 float16 = 256B
constexpr uint32_t BUFFER_NUM       = 2;                             // 双缓冲槽位数
constexpr uint32_t QUEUE_COUNT      = 3;                             // inQueueX, inQueueY, outQueueZ
constexpr uint32_t DEFAULT_CORE_NUM = 8;
constexpr uint64_t DEFAULT_UB_BYTES = 196608;                        // 192 KB 保守默认 UB
constexpr uint32_t MAX_TILE_ELEMS   = 4096;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::StorageShape *xShape = context->GetInputShape(0);
    const gert::StorageShape *yShape = context->GetInputShape(1);
    if (xShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape &xStorage = xShape->GetStorageShape();
    const gert::Shape &yStorage = yShape->GetStorageShape();
    if (xStorage.GetDimNum() != 2 || yStorage.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }

    int64_t dim0Signed = xStorage.GetDim(0);
    int64_t dim1Signed = xStorage.GetDim(1);
    if (dim0Signed < 0 || dim1Signed < 0 ||
        dim0Signed != yStorage.GetDim(0) ||
        dim1Signed != yStorage.GetDim(1)) {
        return ge::GRAPH_FAILED;
    }

    // 显式校验 N2 * N1 不溢出 uint64_t，并预留 ALIGN_ELEMS 余量确保向上取整不回绕
    uint64_t dim0 = static_cast<uint64_t>(dim0Signed);
    uint64_t dim1 = static_cast<uint64_t>(dim1Signed);
    constexpr uint64_t MAX_SAFE_TOTAL = std::numeric_limits<uint64_t>::max() - ALIGN_ELEMS;
    if (dim0 > 0 && dim1 > MAX_SAFE_TOTAL / dim0) {
        return ge::GRAPH_FAILED;
    }
    uint64_t totalLength = dim0 * dim1;

    AddCustomTilingData tiling;
    if (totalLength == 0) {
        context->SetBlockDim(1);
        tiling.set_totalLength(0);
        tiling.set_formerLength(0);
        tiling.set_tailLength(0);
        tiling.set_formerNum(0);
        tiling.set_tileLength(ALIGN_ELEMS);
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
        if (coreNum == 0) {
            coreNum = DEFAULT_CORE_NUM;
        }

        uint64_t ubSize = 0;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
        if (ubSize == 0) {
            ubSize = DEFAULT_UB_BYTES;
        }

        // 按 32B (16 个 float16) 切分逻辑块并在多核间均衡分配，确保每核起始地址 32B 对齐
        uint64_t totalBlocks = (totalLength + ALIGN_ELEMS - 1) / ALIGN_ELEMS;
        uint32_t blockDim = (totalBlocks < static_cast<uint64_t>(coreNum))
                                ? static_cast<uint32_t>(totalBlocks)
                                : coreNum;
        if (blockDim == 0) {
            blockDim = 1;
        }

        uint64_t blocksPerCore   = totalBlocks / blockDim;
        uint32_t remainderBlocks = static_cast<uint32_t>(totalBlocks % blockDim);
        uint32_t formerNum       = remainderBlocks;
        uint64_t formerLength    = (formerNum > 0) ? ((blocksPerCore + 1) * ALIGN_ELEMS) : 0;
        uint64_t tailLength      = blocksPerCore * ALIGN_ELEMS;

        // 依据可用 UB 空间计算单次 Tile 长度（保留一半 UB 作为系统预留空间）
        uint64_t usableUbBytes = ubSize / 2;
        uint64_t ubMaxElems64  = usableUbBytes / (QUEUE_COUNT * BUFFER_NUM * FP16_BYTES);
        uint32_t ubMaxElems = (ubMaxElems64 > MAX_TILE_ELEMS)
                                  ? MAX_TILE_ELEMS
                                  : static_cast<uint32_t>(ubMaxElems64);
        ubMaxElems = (ubMaxElems / VECTOR_REPEAT) * VECTOR_REPEAT;
        if (ubMaxElems < ALIGN_ELEMS) {
            ubMaxElems = ALIGN_ELEMS;
        }

        uint64_t maxCoreElems = (formerNum > 0) ? formerLength : tailLength;
        uint32_t tileLength = (maxCoreElems < static_cast<uint64_t>(ubMaxElems))
                                  ? static_cast<uint32_t>(maxCoreElems)
                                  : ubMaxElems;
        tileLength = ((tileLength + ALIGN_ELEMS - 1) / ALIGN_ELEMS) * ALIGN_ELEMS;
        if (tileLength == 0) {
            tileLength = ALIGN_ELEMS;
        }

        context->SetBlockDim(blockDim);
        tiling.set_totalLength(totalLength);
        tiling.set_formerLength(formerLength);
        tiling.set_tailLength(tailLength);
        tiling.set_formerNum(formerNum);
        tiling.set_tileLength(tileLength);
    }

    auto *rawTilingData = context->GetRawTilingData();
    if (rawTilingData == nullptr || rawTilingData->GetCapacity() < tiling.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tiling.GetDataSize());
    context->SetTilingKey(1);

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace != nullptr) {
        currentWorkspace[0] = 0;
    }

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {

static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *yShape = context->GetInputShape(1);
    gert::Shape *zShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr || zShape == nullptr) {
        return GRAPH_FAILED;
    }
    // 规格约定为 2 维张量 [N2, N1] 且输入形状一致
    if (xShape->GetDimNum() != 2 || yShape->GetDimNum() != 2 ||
        xShape->GetDim(0) != yShape->GetDim(0) ||
        xShape->GetDim(1) != yShape->GetDim(1)) {
        return GRAPH_FAILED;
    }
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return GRAPH_SUCCESS;
}

} // namespace ge

namespace ops {

class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape)
            .SetInferDataType(ge::InferDataType);

        // 与顶层 CMakeLists.txt 及 build.sh 默认目标 ascend910b 保持一致，
        // 保证非 32B 对齐尾块可直接由硬件 DataCopyPad 精确搬运。
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};

OP_ADD(AddCustom);

} // namespace ops

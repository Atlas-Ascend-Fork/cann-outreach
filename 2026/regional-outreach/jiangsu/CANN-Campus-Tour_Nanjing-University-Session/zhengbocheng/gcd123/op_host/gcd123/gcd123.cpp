/**
 * Gcd123 算子 Host 侧 Tiling 实现
 *
 * 职责：
 *  1. 读取输入 self / other 的 shape（不足 4 维时高位补 1）；
 *  2. 计算 Broadcast 后的输出 shape（两输入必须满足 4D 广播语义，否则 tiling 失败）；
 *  3. 计算三个 tensor 的总元素数与分维内步长（供 kernel 做索引映射）；
 *  4. 按 out 总元素数与 AICore 数量做 1D 块切分。
 */
#include <cstdint>

#include "register/op_def_registry.h"
#include "tiling/platform.h"
#include "tiling/tiling_data_base.h"

#include "common/util.h"
#include "gcd123_tiling.h"

using namespace AscendC;

namespace ge {

namespace {

// 计算广播输出 shape：每一维两输入相等、或其中一维为 1
void CalcBroadcastShape(const uint32_t *selfShape, const uint32_t *otherShape, uint32_t *outShape) {
    for (uint32_t d = 0; d < GCD123_DIM; ++d) {
        const uint32_t s = selfShape[d];
        const uint32_t o = otherShape[d];
        if (s == o) {
            outShape[d] = s;
        } else if (s == 1) {
            outShape[d] = o;
        } else if (o == 1) {
            outShape[d] = s;
        } else {
            outShape[d] = 0;  // 不可广播标记
        }
    }
}

// 计算总元素数与分维内步长（行主序，dim0 最外层）
void CalcShapeInfo(const uint32_t *shape, uint32_t *total, uint32_t *dimStride) {
    *total = 1;
    for (int d = GCD123_DIM - 1; d >= 0; --d) {
        dimStride[d] = *total;
        *total *= shape[d];
    }
}

// 1D 块切分：每个 AICore 每轮处理 blockSize 个连续 out 元素
void BlockTiling(const uint32_t outTotal, const uint32_t coreCount,
                 uint32_t *blockNum, uint32_t *blockSize, uint32_t *padCount) {
    *blockSize = 256;
    const uint32_t totalBlocks = gcd123::CeilDiv(outTotal, *blockSize);
    *blockNum = gcd123::CeilDiv(totalBlocks, coreCount);
    *padCount = outTotal % *blockSize;
}

// 从 Shape 读取第 d 维尺寸；越界或非正时按 1 处理
uint32_t GetShapeDim(const Shape &shape, uint32_t d) {
    if (d < static_cast<uint32_t>(shape.GetDimCount())) {
        const int64_t v = shape.GetDim(d);
        if (v > 0) {
            return static_cast<uint32_t>(v);
        }
    }
    return 1;
}

}  // namespace

Tiling *Gcd123TilingFunc(TilingContext *context) {
    TilingDataCreator<Gcd123TilingData> tilingDataCreator(context, GetGcd123TilingDataSize());
    auto *tilingData = tilingDataCreator.GetTilingData();
    if (tilingData == nullptr) {
        return nullptr;
    }

    // 1. 读取输入 shape（补齐为 4 维）
    const auto &selfDesc = context->GetInputDesc(0);
    const auto &otherDesc = context->GetInputDesc(1);
    const Shape &selfShapeIn = selfDesc->GetShape();
    const Shape &otherShapeIn = otherDesc->GetShape();

    uint32_t selfShape[GCD123_DIM] = {1, 1, 1, 1};
    uint32_t otherShape[GCD123_DIM] = {1, 1, 1, 1};
    for (uint32_t d = 0; d < GCD123_DIM; ++d) {
        selfShape[d] = GetShapeDim(selfShapeIn, d);
        otherShape[d] = GetShapeDim(otherShapeIn, d);
    }

    // 2. 计算广播输出 shape；不满足广播关系则 tiling 失败
    uint32_t outShape[GCD123_DIM];
    CalcBroadcastShape(selfShape, otherShape, outShape);
    for (uint32_t d = 0; d < GCD123_DIM; ++d) {
        if (outShape[d] == 0) {
            return nullptr;
        }
    }

    // 3. 总元素数与分维内步长
    CalcShapeInfo(selfShape, &tilingData->selfTotal, tilingData->selfDimStride);
    CalcShapeInfo(otherShape, &tilingData->otherTotal, tilingData->otherDimStride);
    CalcShapeInfo(outShape, &tilingData->outTotal, tilingData->outDimStride);

    // 4. 块切分
    const uint32_t coreCount = tilingDataCreator.GetCoreNum();
    BlockTiling(tilingData->outTotal, coreCount,
                &tilingData->blockNum, &tilingData->blockSize, &tilingData->padCount);
    tilingData->coreCount = coreCount;

    // 5. 写入 shape
    for (uint32_t d = 0; d < GCD123_DIM; ++d) {
        tilingData->outShape[d] = outShape[d];
        tilingData->selfShape[d] = selfShape[d];
        tilingData->otherShape[d] = otherShape[d];
    }

    return tilingDataCreator.release();
}

REGISTER_TILING_DEFAULT(Gcd123, GeLoweringInputs, Gcd123TilingFunc)

}  // namespace ge

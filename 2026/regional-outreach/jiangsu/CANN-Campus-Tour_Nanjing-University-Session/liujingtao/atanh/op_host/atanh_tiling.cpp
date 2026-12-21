/**
 * atanh 算子 Tiling 实现
 *
 * 分块策略:
 * - 总元素数 = N4 * N3 * N2 * N1
 * - 每块处理 128 元素（与 kernel 中 BLOCK_LEN 一致）
 * - 根据 core 数量动态分配 block
 */

#include "atanh_tiling.h"
#include "register/op_kernel_registry.h"
#include "register/register_impl.h"
#include "acl/acl.h"

using namespace optiling;

class AtanhTiler : public OpTiler {
public:
    explicit AtanhTiler(const AtanhCompileInfo &compileInfo) : compileInfo_(compileInfo) {}

    ge::graphStatus InferShape(gert::InferShapeContext *context) const override
    {
        // 输入输出 shape 相同
        const gert::Shape *xShape = context->GetInputShape(0);
        gert::Shape *yShape = context->GetOutputShape(0);
        *yShape = *xShape;
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus InferDataType(gert::InferDataTypeContext *context) const override
    {
        // 输出数据类型与输入一致
        context->SetOutputDataType(0, context->GetInputDataType(0));
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus TilingFunc(gert::TilingContext *context) const override
    {
        // 获取输入 shape 并计算总元素数
        const gert::Shape *xShape = context->GetInputShape(0);
        uint64_t totalSize = 1;
        for (size_t i = 0; i < xShape->GetDimNum(); i++) {
            totalSize *= xShape->GetDim(i);
        }

        // 分块配置
        uint32_t blockSize = 128;  // 与 kernel BLOCK_LEN 一致
        uint32_t coreNum = compileInfo_.coreNum;
        if (coreNum == 0) {
            coreNum = 20;  // 默认 20 个 AI Core（Ascend 910）
        }

        // 计算每个 core 需要处理的块数
        uint32_t numBlocks = (totalSize + blockSize - 1) / blockSize;
        uint32_t blocksPerCore = (numBlocks + coreNum - 1) / coreNum;
        uint32_t perBlockIter = (blocksPerCore * blockSize + blockSize - 1) / blockSize;

        // 填充 tiling 数据
        AtanhTilingData *tilingData = context->GetTilingData<AtanhTilingData>();
        if (tilingData == nullptr) {
            return ge::GRAPH_FAILED;
        }

        tilingData->totalSize = totalSize;
        tilingData->perBlockIter = perBlockIter;
        tilingData->numBlocks = numBlocks;
        tilingData->blockSize = blockSize;

        // 设置 block 维度
        context->SetBlockDim(coreNum);

        return ge::GRAPH_SUCCESS;
    }

private:
    AtanhCompileInfo compileInfo_;
};

// 注册 tiling 函数
REG_TILING_FUNC(Atanh, AtanhTiler)
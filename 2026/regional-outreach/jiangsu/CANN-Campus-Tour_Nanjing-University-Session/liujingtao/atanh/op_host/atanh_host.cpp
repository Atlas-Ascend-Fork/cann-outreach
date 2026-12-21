/**
 * atanh 算子 Host 侧主实现
 *
 * 职责:
 * - 算子注册与元信息配置
 * - 编译期信息获取（AI Core 数量）
 * - 算子执行入口
 * - 动态 shape 支持（可选）
 */

#include "atanh_tiling.h"
#include "register/op_kernel_registry.h"
#include "acl/acl.h"
#include <memory>
#include <vector>

using namespace optiling;

// 算子原型注册
class AtanhProto : public OpProto {
public:
    AtanhProto() = default;

    const char *Name() const override { return "Atanh"; }

    ge::graphStatus InferShape(gert::InferShapeContext *context) const override
    {
        const gert::Shape *xShape = context->GetInputShape(0);
        gert::Shape *yShape = context->GetOutputShape(0);
        *yShape = *xShape;
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus InferDataType(gert::InferDataTypeContext *context) const override
    {
        context->SetOutputDataType(0, context->GetInputDataType(0));
        return ge::GRAPH_SUCCESS;
    }
};

// 算子编译期信息
class AtanhCompileInfoHandler : public OpCompileInfoHandler {
public:
    AtanhCompileInfoHandler() = default;

    ge::graphStatus GetCompileInfo(gert::CompileInfoContext *context) const override
    {
        // 获取 AI Core 数量
        uint32_t coreNum = 20;  // Ascend 910 默认 20 核
        aclrtGetSocChipInfo(socInfo);
        coreNum = socInfo.coreNum;

        AtanhCompileInfo *compileInfo = context->GetCompileInfo<AtanhCompileInfo>();
        if (compileInfo == nullptr) {
            return ge::GRAPH_FAILED;
        }
        compileInfo->coreNum = coreNum;

        return ge::GRAPH_SUCCESS;
    }

private:
    aclSocChipInfo socInfo;
};

// 算子注册宏
REGISTER_OPPROTO(Atanh, AtanhProto)
REGISTER_OPCOMPILEINFO(Atanh, AtanhCompileInfoHandler)

// 算子执行入口（Host 侧调用）
extern "C" ge::graphStatus AtanhRun(
    void *xAddr,           // 输入地址
    void *yAddr,           // 输出地址
    uint32_t totalSize,    // 元素总数
    uint32_t streamId)     // 流 ID
{
    // 获取设备资源
    aclrtStream stream;
    aclrtCreateStream(&stream);

    // 分配设备内存（如果需要动态分配）
    // 实际使用中，地址由框架传入

    // 启动 kernel
    dim3 gridDim(1);
    dim3 blockDim(256);
    
    // 配置 tiling 参数
    AtanhTilingData tilingData;
    uint32_t blockSize = 128;
    tilingData.totalSize = totalSize;
    tilingData.blockSize = blockSize;
    tilingData.numBlocks = (totalSize + blockSize - 1) / blockSize;
    tilingData.perBlockIter = (tilingData.numBlocks + 19) / 20;  // 20 核

    // 启动 kernel 执行
    aclrtLaunchKernel(
        "atanh_kernel",
        gridDim, blockDim,
        0, stream,
        xAddr, yAddr, &tilingData);

    // 同步等待
    aclrtSynchronizeStream(stream);

    // 销毁流
    aclrtDestroyStream(stream);

    return ge::GRAPH_SUCCESS;
}
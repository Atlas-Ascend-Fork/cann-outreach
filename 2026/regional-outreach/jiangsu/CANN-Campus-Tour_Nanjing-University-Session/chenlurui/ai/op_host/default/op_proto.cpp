/**
 * @file op_proto.cpp
 * AddCustom 算子 Host 侧实现。
 *
 * 提供算子框架所需的三个回调：
 *   - AddCustomInferShape       : 推断输出 shape（z 与输入 x 形状一致）
 *   - AddCustomGetWorkspaceSize : 计算额外 workspace（本算子为 0）
 *   - AddCustomTilingFunc       : 填充 AddCustomTiling（分块参数）
 *
 * 依赖：
 *   - op_proto.h          : 由 CANN 算子工具在构建期生成的头文件
 *                           （包含算子元信息与注册接口）
 *   - add_custom_tiling.h : 由 op_host/add_custom.tiling 生成的 Tiling 结构
 *
 * 算子定义：
 *   - 输入 x / y：2D [N2, N1]，float16（half），ND 格式
 *   - 输出 z   ：2D [N2, N1]，float16（half），ND 格式
 */
#include <cstdint>
#include "op_proto.h"
#include "tiling/tiling_data.h"
#include "add_custom_tiling.h"

// 每个 block 处理的最大元素数（half）。
// 需与 op_kernel/add_custom.cc 中的 BLOCK_SIZE 保持一致。
namespace {
constexpr uint32_t kBlockSize = 16 * 1024;
}  // namespace

// ---------------------------------------------------------------------------
// InferShape：输出 z 的形状与输入 x 相同（逐元素加法不改变形状）
// ---------------------------------------------------------------------------
void AddCustomInferShape(OpContext *ctx, InferShapeContext *inferContext)
{
    (void)ctx;
    const auto *inputShape = inferContext->GetInputShape(0);
    inferContext->SetOutputShape(0, inputShape);
}

// ---------------------------------------------------------------------------
// GetWorkspaceSize：本算子不需要额外 workspace
// ---------------------------------------------------------------------------
void AddCustomGetWorkspaceSize(OpContext *ctx, GetWorkspaceSizeContext *context)
{
    (void)ctx;
    context->SetWorkspaceSize(0);
}

// ---------------------------------------------------------------------------
// Tiling：将输入张量信息转换为 kernel 所需分块参数
//   输入 x / y 为 2D [N2, N1]，float16，ND 格式
// ---------------------------------------------------------------------------
void AddCustomTilingFunc(OpContext *ctx, TilingContext *tilingContext)
{
    (void)ctx;
    auto *tiling = tilingContext->GetTensorTiling<AddCustomTiling>();

    const auto *input = tilingContext->GetInput(0);
    const uint32_t rank = input->GetRank();
    const uint32_t *shape = input->GetShape();

    // 元素总数 = 各维度的乘积（2D 时为 N2 * N1）
    uint64_t total = 1;
    for (uint32_t i = 0; i < rank; ++i) {
        total *= shape[i];
    }

    tiling->totalElements = static_cast<uint32_t>(total);
    tiling->blockSize = kBlockSize;
    tiling->blockCount = static_cast<uint32_t>((total + kBlockSize - 1) / kBlockSize);
    if (tiling->blockCount == 0) {
        tiling->blockCount = 1;
    }

    auto *tilingData = tilingContext->GetTilingData();
    tiling->ToTilingData(*tilingData);
}

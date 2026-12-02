/**
 * @file add_custom.cc
 * @brief add_custom 算子 Host 侧实现：tiling 计算与 Kernel 启动
 *
 * 算子定义：z = x + y（逐元素加法）
 * 输入 x、y 与输出 z 均为 2 维 [N2, N1] float16 ND 张量。
 */
#include <cstdint>

#include "register/op_def_registry.h"
#include "add_custom_tiling.h"

using namespace ge;

namespace ge {

constexpr int32_t TILING_DEFAULT_BLOCK_DIM = 16;
constexpr int32_t TILING_MAX_BLOCK_DIM = 32;
constexpr int32_t TILING_MIN_BLOCK_DIM = 1;

/**
 * @brief Tiling 计算：统计输入总元素数，确定当前 Core 的数据范围
 *
 * @param hqInfo 算子输入输出信息
 * @param tiling tiling 数据输出
 */
void TilingAddCustomFunc(const ge::HQINFO &hqInfo, optiling::TilingAddCustom *tiling)
{
    if (tiling == nullptr) {
        GE_LOGE("TilingAddCustomFunc: tiling is null");
        return;
    }

    // 输入 x 为 2 维 [N2, N1] 张量，总元素数 = N2 * N1
    uint64_t totalSize = static_cast<uint64_t>(hqInfo.inputDim[0][0]) *
                         static_cast<uint64_t>(hqInfo.inputDim[0][1]);
    tiling->totalSize = totalSize;

    // 本示例在 1 个 AI Core 上执行，不做数据并行切分
    tiling->coreNum = 1;
    tiling->curSize = totalSize;
    tiling->curOffset = 0;
    tiling->blockDim = TILING_DEFAULT_BLOCK_DIM;
}

/**
 * @brief 获取 blockDim
 *
 * @param tilingData tiling 数据
 * @param blockDim   blockDim 输出
 * @return true 成功；false 失败
 */
bool SetBlockDim(const ge::TilingData *tilingData, void **blockDim)
{
    if (tilingData == nullptr || blockDim == nullptr) {
        GE_LOGE("SetBlockDim: tilingData or blockDim is null");
        return false;
    }
    optiling::TilingAddCustom *tiling = (optiling::TilingAddCustom *)tilingData;
    *blockDim = &tiling->blockDim;
    return true;
}

/**
 * @brief Kernel 启动函数：取出 GM 地址并调用 Ascend C 实现
 *
 * @param tilingData tiling 数据
 * @param kernelArgs Kernel 参数（含输入输出 GM 地址）
 * @param blockDim   blockDim
 * @return 0 成功；非 0 失败
 */
int32_t KernelAddCustom(const ge::TilingData *tilingData, const ge::KernelArgs *kernelArgs,
                        void **blockDim)
{
    if (tilingData == nullptr || kernelArgs == nullptr) {
        GE_LOGE("KernelAddCustom: tilingData or kernelArgs is null");
        return 1;
    }

    optiling::TilingAddCustom *tiling = (optiling::TilingAddCustom *)tilingData;
    uint64_t xGm = kernelArgs->getGmAddr(0);
    uint64_t yGm = kernelArgs->getGmAddr(1);
    uint64_t zGm = kernelArgs->getGmAddr(2);

    optiling::AddCustom(xGm, yGm, zGm, tiling);
    return 0;
}

} // namespace ge

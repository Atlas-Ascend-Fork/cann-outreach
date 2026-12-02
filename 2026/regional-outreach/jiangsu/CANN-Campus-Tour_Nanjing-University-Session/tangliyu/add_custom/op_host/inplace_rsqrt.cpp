/**
 * @file inplace_rsqrt.cpp
 * @brief InplaceRsqrt 算子 Host 侧 tiling 计算逻辑
 *
 * 4 维形状 [N4, N3, N2, N1] 在 tiling 阶段被展平为总元素数
 * totalLength = N4 * N3 * N2 * N1，数据类型 float16（half），
 * 数据格式 ND，无任何对齐约束，任意大小均可正确处理。
 */
#include <cstdint>
#include <vector>

#include "inplace_rsqrt_tiling.h"

namespace {
// 每个 tile 最多 16K 个 half 元素（每份 UB 缓冲 32KB，
// 双缓冲输入/输出共 4 份，占用 128KB，留足 UB 空间给内部临时量）
constexpr uint32_t MAX_TILE_ELEMS = 16384U;
// 默认使用的 AI Core 数上限（可按具体芯片型号在 main 中覆盖）
constexpr uint32_t DEFAULT_CORE_NUM = 8U;

inline uint32_t CeilDiv(uint32_t a, uint32_t b)
{
    return (a + b - 1U) / b;
}
} // namespace

/**
 * @brief 生成 tiling 数据
 * @param totalLength 输入张量元素总数（half 个数）
 * @param coreNum     可用的 AI Core 数
 * @return 填充好的 tiling 结构体（POD，可整体拷贝到 Device 侧）
 */
extern "C" InplaceRsqrtTilingData GenerateTiling(int64_t totalLength, uint32_t coreNum)
{
    InplaceRsqrtTilingData tiling;
    (void)memset_s(&tiling, sizeof(tiling), 0, sizeof(tiling));

    tiling.totalLength = static_cast<uint32_t>(totalLength);
    if (tiling.totalLength == 0U) {
        return tiling;
    }

    if (coreNum == 0U) {
        coreNum = DEFAULT_CORE_NUM;
    }
    // 多核均匀切分（向上取整），Kernel 侧按 idx*blockLength 偏移并对越界部分裁剪
    uint32_t blockLength = CeilDiv(tiling.totalLength, coreNum);
    tiling.blockLength = blockLength;
    tiling.tileLength = blockLength > MAX_TILE_ELEMS ? MAX_TILE_ELEMS : blockLength;
    return tiling;
}

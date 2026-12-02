/**
 * @file    tiling.cc
 * @brief   add_custom 算子 Host 侧 Tiling 计算
 *
 * 根据输入张量形状计算 Kernel 侧所需的 Tiling 参数：
 *   - totalSize：张量总元素数（N2 * N1）
 *   - blockNum ：整块数量（每块 BLOCK_SIZE 个元素）
 *   - tailNum  ：尾部元素数量（不足一整块的部分）
 *
 * BLOCK_SIZE 与 op_kernel/add_custom.cc 中保持一致。
 */
#include "tiling.h"
#include "register/tiling_api.h"

// 每块处理的元素个数，需与 op_kernel/add_custom.cc 中的定义一致
constexpr uint32_t BLOCK_SIZE = 16384;

// add_custom 算子 Tiling 实现
class AddCustomTiling : public AscendC::TilingAPI {
public:
    // Tiling 计算入口
    int32_t ComputeTiling(AscendC::TilingContext &context) {
        // 输入 x 为 2 维张量 [N2, N1]
        auto const &xShape = context.GetInputShape(0);
        uint32_t const n2 = static_cast<uint32_t>(xShape.Dims()[0]);
        uint32_t const n1 = static_cast<uint32_t>(xShape.Dims()[1]);
        uint32_t const totalSize = n2 * n1;

        tilingData.totalSize = totalSize;
        tilingData.blockNum = totalSize / BLOCK_SIZE;
        tilingData.tailNum = totalSize % BLOCK_SIZE;
        return 0;
    }

    // 获取 Tiling 数据指针
    void *GetData() { return &tilingData; }

    // 获取 Tiling 数据大小
    uint32_t GetSize() { return static_cast<uint32_t>(sizeof(AddTilingData)); }

private:
    AddTilingData tilingData{};  // Tiling 参数
};

// 注册 add_custom 算子的 Tiling 实现
ASCEND_REGISTER_TILING("add_custom", AddCustomTiling);

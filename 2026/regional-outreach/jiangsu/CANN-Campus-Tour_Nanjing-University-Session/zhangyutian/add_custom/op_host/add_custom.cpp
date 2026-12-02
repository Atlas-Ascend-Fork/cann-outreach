/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧 Tiling 实现
 *
 * 算子功能：z = x + y（逐元素加法）
 * 输入/输出：2D 张量 [N2, N1]，float16 (half)，ND 格式
 */
#include "add_custom_tiling.h"

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

/**
 * @brief add_custom 算子 Tiling 类
 *
 * 将 2D 张量展平为一维元素序列，按 blockSize 分块，
 * 设备核以块为单位搬运 GM->UB、计算、UB->GM。
 */
class AddCustomTiling : public te::CNodeTiling {
public:
    explicit AddCustomTiling() = default;
    ~AddCustomTiling() override = default;

    /**
     * @brief 从上下文读取输入形状，计算分块参数
     */
    te::Status InitTilingData(te::TilingContext *context) override
    {
        CHECK_TILING_DATA(context, x);
        CHECK_TILING_DATA(context, y);
        CHECK_TILING_DATA(context, z);

        // 校验 2D 形状 [N2, N1]
        auto shapeX = x.GetShape();
        auto shapeY = y.GetShape();
        if (shapeX.size() != 2 || shapeY.size() != 2) {
            (void)context->GetPlatformInfo().LogError("add_custom: x/y must be 2D tensors [N2, N1]");
            return te::TILING_ERROR;
        }
        // 校验形状一致
        if (shapeX[0] != shapeY[0] || shapeX[1] != shapeY[1]) {
            (void)context->GetPlatformInfo().LogError("add_custom: x and y shape mismatch");
            return te::TILING_ERROR;
        }

        int32_t n2 = static_cast<int32_t>(shapeX[0]);
        int32_t n1 = static_cast<int32_t>(shapeX[1]);
        totalSize_ = n2 * n1;

        blockSize_ = BLOCK_SIZE;
        blockCount_ = (totalSize_ + blockSize_ - 1) / blockSize_;
        lastBlockSize_ = totalSize_ - (blockCount_ - 1) * blockSize_;

        return te::SUCCESS;
    }

    /**
     * @brief 将分块参数写入 Tiling 数据缓冲区
     */
    te::Status Process() override
    {
        auto tilingData = GetTilingData<AddCustomTilingData>();
        tilingData->totalSize = totalSize_;
        tilingData->blockSize = blockSize_;
        tilingData->blockCount = blockCount_;
        tilingData->lastBlockSize = lastBlockSize_;
        return te::SUCCESS;
    }

private:
    static constexpr int32_t BLOCK_SIZE = 8192; ///< 每块元素个数 (8192 * 2B = 16KB/块)

    int32_t totalSize_ = 0;
    int32_t blockSize_ = 0;
    int32_t blockCount_ = 0;
    int32_t lastBlockSize_ = 0;
};

} // namespace optiling

namespace ge {
static OpDefRegistry<optiling::AddCustomTiling> addCustomOpDefRegistry("add_custom");
} // namespace ge

/**
 * AddCustom 算子 Host 侧实现
 * 功能: z = x + y (逐元素加法)
 * Shape: [N2, N1], 数据类型: float16, 格式: ND
 */

#include "add_custom_tiling.h"
#include "register/register.h"
#include "platform/platform_interface.h"
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace add_custom {

// 每个 block 处理的最大元素数
static const uint32_t BLOCK_DIM = 256;
static const uint32_t MAX_EACH_ITER = 8192;

// Tiling 函数：计算分块参数
class AddCustomTilingFunc {
public:
    static ge::graphStatus TilingFunc(gert::TilingContext* context)
    {
        OP_LOGD("AddCustomTilingFunc::TilingFunc start.");

        // 1. 获取输入 shape
        const ge::Shape& inputShape = context->GetInputShape(0);
        if (inputShape.GetShapeSize() != 2) {
            OP_LOGE("AddCustom", "Input shape must be 2D, got %zuD.", inputShape.GetShapeSize());
            return ge::GRAPH_FAILED;
        }

        int64_t N2 = inputShape.GetDim(0);
        int64_t N1 = inputShape.GetDim(1);
        if (N2 <= 0 || N1 <= 0) {
            OP_LOGE("AddCustom", "Invalid input shape: [%ld, %ld].", N2, N1);
            return ge::GRAPH_FAILED;
        }

        int64_t totalNum = N2 * N1;

        // 2. 获取核数
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        uint32_t aicNum = ascendcPlatform.GetCoreNumAic();
        if (aicNum == 0) {
            OP_LOGE("AddCustom", "Failed to get AIC core num.");
            return ge::GRAPH_FAILED;
        }

        // 3. 计算分块参数
        uint32_t eachIter = BLOCK_DIM * 2;  // 每迭代处理 512 个元素
        if (eachIter > MAX_EACH_ITER) {
            eachIter = MAX_EACH_ITER;
        }

        // 保证每个核至少处理一个块
        uint32_t coreNum = std::min<uint32_t>(aicNum, (totalNum + eachIter - 1) / eachIter);
        if (coreNum == 0) coreNum = 1;

        uint32_t singleCoreLoop = (totalNum + coreNum * eachIter - 1) / (coreNum * eachIter);
        if (singleCoreLoop == 0) singleCoreLoop = 1;

        uint32_t loopNum = singleCoreLoop * coreNum;

        // 4. 设置 tiling 数据
        AddCustomTilingData tilingData;
        tilingData.set_totalNum(totalNum);
        tilingData.set_N1(N1);
        tilingData.set_N2(N2);
        tilingData.set_eachIter(eachIter);
        tilingData.set_tailNum(totalNum % eachIter);
        tilingData.set_loopNum(loopNum);
        tilingData.set_coreNum(coreNum);
        tilingData.set_singleCoreLoop(singleCoreLoop);

        context->SetTilingData(tilingData);
        context->SetBlockDim(coreNum);

        OP_LOGD("AddCustomTilingFunc::TilingFunc end. totalNum=%ld, coreNum=%u, eachIter=%u.",
                 totalNum, coreNum, eachIter);

        return ge::GRAPH_SUCCESS;
    }
};

// 注册 Tiling 函数
REGISTER_SHAPE_INFER_AND_TILING_FUNC(AddCustom, AddCustomTilingFunc::TilingFunc);

}  // namespace add_custom
}  // namespace optiling
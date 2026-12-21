#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "tiling/tiling_api.h"

namespace optiling {

enum {
    ADD_CUSTOM_TILING_KEY_BASE = 0
};

const uint64_t ADD_CUSTOM_OPERATE_TYPE = 0;  // 默认算子类型，预留扩展

class AddCustomTilingInfo {
public:
    static ge::graphStatus TilingFunc(gert::TilingContext *context)
    {
        if (context == nullptr) {
            return ge::GRAPH_FAILED;
        }

        const ge::Shape &xShape = context->GetInputDesc(0)->GetShape();
        const ge::Shape &yShape = context->GetInputDesc(1)->GetShape();

        if (xShape.GetDimNum() != 2 || yShape.GetDimNum() != 2) {
            return ge::GRAPH_FAILED;
        }

        int64_t n2 = xShape.GetDim(0);
        int64_t n1 = xShape.GetDim(1);
        if (n1 != yShape.GetDim(1) || n2 != yShape.GetDim(0)) {
            return ge::GRAPH_FAILED;
        }

        uint64_t totalNum = static_cast<uint64_t>(n2 * n1);
        uint32_t coreNum = static_cast<uint32_t>(rtCapabilities::Rtmgt::GetSocSpec()->aNpuCoreCnt);
        if (coreNum == 0) {
            coreNum = 1;
        }
        uint32_t perCoreNum = static_cast<uint32_t>((totalNum + coreNum - 1) / coreNum);
        if (perCoreNum == 0) {
            perCoreNum = 1;
        }

        context->SetBlockDim(coreNum);

        AddCustomTilingData *tiling = context->GetRawTilingData()->GetData();
        tiling->totalNum = totalNum;
        tiling->blockNum = coreNum;
        tiling->perCoreNum = perCoreNum;

        return ge::GRAPH_SUCCESS;
    }
};

struct AddCustomTilingData {
    uint64_t totalNum;
    uint32_t blockNum;
    uint32_t perCoreNum;
};

}  // namespace optiling

#endif  // ADD_CUSTOM_TILING_H
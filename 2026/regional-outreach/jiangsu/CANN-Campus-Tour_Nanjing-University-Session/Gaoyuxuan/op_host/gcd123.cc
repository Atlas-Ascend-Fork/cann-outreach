/*!
 * Copyright (c) 2026 AtomGit
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstdint>
#include <vector>

#include "register/op_def_register.h"
#include "op_log.h"
#include "op_tiling.h"

namespace opt {

constexpr int32_t GCD_MAX_DIM = 4;

// 与 op_kernel/gcd123_ascendc_t.h 中 GCD123TilingData 完全一致
struct GCD123TilingData {
    int32_t selfShape[GCD_MAX_DIM];
    int32_t otherShape[GCD_MAX_DIM];
    int32_t outShape[GCD_MAX_DIM];
};

bool Gcd123TilingFunc(const CNodePtr &cnode, const ge::GraphPtr &graph)
{
    const auto &selfDesc = cnode->GetTensorDesc("self");
    const auto &otherDesc = cnode->GetTensorDesc("other");
    const auto &outDesc = cnode->GetTensorDesc("out");

    if (selfDesc.Dim() != GCD_MAX_DIM || otherDesc.Dim() != GCD_MAX_DIM || outDesc.Dim() != GCD_MAX_DIM) {
        OP_LOGE("gcd123: all tensors must be 4D, got self=%u other=%u out=%u",
                selfDesc.Dim(), otherDesc.Dim(), outDesc.Dim());
        return false;
    }

    GCD123TilingData tiling{};
    for (int32_t i = 0; i < GCD_MAX_DIM; ++i) {
        tiling.selfShape[i] = static_cast<int32_t>(selfDesc.GetDim(i));
        tiling.otherShape[i] = static_cast<int32_t>(otherDesc.GetDim(i));
        tiling.outShape[i] = static_cast<int32_t>(outDesc.GetDim(i));
    }

    // broadcast 校验：每个维度 self/other 必须相等或其中之一为 1，且 out == max(self, other)
    for (int32_t i = 0; i < GCD_MAX_DIM; ++i) {
        const int32_t s = tiling.selfShape[i];
        const int32_t o = tiling.otherShape[i];
        const int32_t out = tiling.outShape[i];
        if (s == 1 || o == 1 || s == o) {
            if (out != ((s >= o) ? s : o)) {
                OP_LOGE("gcd123: out dim[%d]=%d, expected %d", i, out, (s >= o) ? s : o);
                return false;
            }
        } else {
            OP_LOGE("gcd123: dim[%d] self=%d other=%d is not broadcast-compatible", i, s, o);
            return false;
        }
    }

    const auto &dataType = outDesc.GetDataType();
    if (dataType != ge::DT_FLOAT16) {
        OP_LOGE("gcd123: out data type must be float16, got %d", dataType);
        return false;
    }

    auto tilingData = std::make_shared<ge::Tensor>(sizeof(GCD123TilingData));
    auto tilingDataPtr = tilingData->GetData().GetPtr<uint8_t>();
    if (tilingDataPtr == nullptr) {
        OP_LOGE("gcd123: failed to allocate tiling data");
        return false;
    }
    *reinterpret_cast<GCD123TilingData *>(tilingDataPtr) = tiling;
    cnode->SetExtraTilingData(tilingData);
    return true;
}

} // namespace opt

namespace ops {

class Gcd123 : public OpDef {
public:
    explicit Gcd123(const char *name) : OpDef(name) {}

    void Register() override
    {
        this->Input("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format(ge::FORMAT_ND)
            .Shape("4D");
        this->Input("other")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format(ge::FORMAT_ND)
            .Shape("4D");
        this->Output("out")
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format(ge::FORMAT_ND)
            .Shape("4D");

        this->AICore()
            .AddExecFunc("op_kernel/gcd123.h")
            .SetIntrinsic("gcd123")
            .SetTilingFunc(opt::Gcd123TilingFunc);

        this->AddProp("self")
            .DataType({ge::DT_FLOAT16});
        this->AddProp("other")
            .DataType({ge::DT_FLOAT16});

        this->SetAttr("shape_infer_func", [](const CNodePtr &cnode) {
            return true;
        });
    }
};

REGISTER_OP(Gcd123).OpName("gcd123").Desc("Greatest Common Divisor with 4D broadcast").SetAiCoreImpl(Gcd123);

} // namespace ops

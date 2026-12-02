#include "register/register.h"
#include "kernel/operator.h"
#include "kernel/tile.h"
#include <vector>
#include <numeric>
using namespace std;
using namespace ge;
using namespace kernel;

namespace {
const char* const OP_NAME = "AtanhCustom";
constexpr uint32_t BLOCK_SIZE = 256;
}

static Status AtanhTiling(const vector<KernelTensor*>& inputs,
                          const vector<KernelTensor*>& outputs,
                          KernelContext* ctx)
{
    auto srcShape = inputs[0]->GetShape();
    uint32_t totalElem = 1;
    for (auto s : srcShape) { totalElem *= s; }

    vector<uint32_t> tilingData;
    tilingData.push_back(totalElem);
    ctx->SetTilingData(tilingData);
    return SUCCESS;
}

static Status AtanhCompute(const vector<KernelTensor*>& inputs,
                          const vector<KernelTensor*>& outputs,
                          KernelContext* ctx)
{
    auto src = inputs[0];
    auto dst = outputs[0];
    auto tiling = ctx->GetTilingData<uint32_t>();
    uint32_t totalNum = tiling[0];

    uint32_t tmpBufSize = GetAtanhTmpBufferFactorSize<half>(BLOCK_SIZE);
    uint8_t* tmpBuffer = ctx->AllocTmpBuffer(tmpBufSize);

    ctx->LaunchKernel("atanh_kernel", src->GetData(), dst->GetData(), totalNum, tmpBuffer);
    ctx->FreeTmpBuffer(tmpBuffer);
    return SUCCESS;
}

REGISTER_CUSTOM_OP(OP_NAME)
    .Input("x", ge::DT_FLOAT16, ge::FORMAT_ND)
    .Output("y", ge::DT_FLOAT16, ge::FORMAT_ND)
    .SetShapeFn([](InferShapeContext* ctx) {
        auto shape = ctx->GetInputShape("x");
        ctx->SetOutputShape("y", shape);
        return SUCCESS;
    })
    .SetTilingFn(AtanhTiling)
    .SetComputeFn(AtanhCompute);

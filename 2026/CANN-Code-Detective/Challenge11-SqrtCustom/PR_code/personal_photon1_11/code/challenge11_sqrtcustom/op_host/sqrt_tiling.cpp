#include <algorithm>
#include <cstdint>
#include <limits>
#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/sqrt_tiling_data.h"
#include "../op_kernel/sqrt_tiling_key.h"
namespace optiling {
static ge::graphStatus SqrtTilingFunc(gert::TilingContext* context) {
 if (context == nullptr || context->GetInputDesc(0) == nullptr || context->GetInputShape(0) == nullptr || context->GetPlatformInfo() == nullptr) return ge::GRAPH_FAILED;
 const auto dtype = context->GetInputDesc(0)->GetDataType();
 if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) return ge::GRAPH_FAILED;
 const auto& shape = context->GetInputShape(0)->GetStorageShape();
 int64_t total = 1;
 for (size_t i=0; i<shape.GetDimNum(); ++i) {
  const int64_t dim=shape.GetDim(i);
  if (dim<0 || (dim!=0 && total>std::numeric_limits<int64_t>::max()/dim)) return ge::GRAPH_FAILED;
  total*=dim;
 }
 auto platform=platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
 const int64_t cores=platform.GetCoreNumAiv();
 uint64_t ubBytes=0; platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB,ubBytes);
 if (cores<=0 || ubBytes<1024) return ge::GRAPH_FAILED;
 const int64_t elementBytes=dtype==ge::DT_FLOAT16 ? 2 : 4;
 const int64_t align=32/elementBytes;
 const int64_t blocks=total==0 ? 1 : std::min<int64_t>(cores,(total+align-1)/align);
 const int64_t block=total==0 ? align : ((total+blocks-1)/blocks+align-1)/align*align;
 const int64_t capacity=static_cast<int64_t>((ubBytes-512)/(4*elementBytes))/align*align;
 if (capacity<align) return ge::GRAPH_FAILED;
 auto* data=context->GetTilingData<SqrtTilingData>();
 auto* workspace=context->GetWorkspaceSizes(1);
 if (data==nullptr || workspace==nullptr || context->GetRawTilingData()==nullptr) return ge::GRAPH_FAILED;
 data->totalNum=total; data->blockFactor=block; data->ubFactor=std::min(block,capacity);
 context->SetBlockDim(total==0 ? 1 : (total+block-1)/block);
 context->SetTilingKey(dtype == ge::DT_FLOAT16 ? GET_TPL_TILING_KEY(SQRT_TPL_SCH_MODE_0) : GET_TPL_TILING_KEY(SQRT_TPL_SCH_MODE_1));
 context->GetRawTilingData()->SetDataSize(sizeof(SqrtTilingData));
 workspace[0]=0;
 return ge::GRAPH_SUCCESS;
}
static ge::graphStatus TilingParseForSqrt(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
struct SqrtCompileInfo {};
IMPL_OP_OPTILING(Sqrt).Tiling(SqrtTilingFunc).TilingParse<SqrtCompileInfo>(TilingParseForSqrt);
}

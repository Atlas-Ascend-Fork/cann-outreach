#include <algorithm>
#include <cstdint>
#include <limits>
#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/leakyrelu_tiling_data.h"
#include "../op_kernel/leakyrelu_tiling_key.h"
namespace optiling {
static ge::graphStatus LeakyreluTilingFunc(gert::TilingContext* context) {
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
 if (context->GetAttrs()==nullptr) return ge::GRAPH_FAILED;
 const float* slope=context->GetAttrs()->GetAttrPointer<float>(0);
 if(slope==nullptr) return ge::GRAPH_FAILED;
 const int64_t elementBytes=dtype==ge::DT_FLOAT16 ? 2 : 4;
 const int64_t align=32/elementBytes;
 const int64_t blocks=total==0 ? 1 : std::min<int64_t>(cores,(total+align-1)/align);
 const int64_t block=total==0 ? align : ((total+blocks-1)/blocks+align-1)/align*align;
 const int64_t capacity=static_cast<int64_t>((ubBytes-512)/(4*elementBytes+12))/align*align;
 if (capacity<align) return ge::GRAPH_FAILED;
 auto* data=context->GetTilingData<LeakyreluTilingData>();
 auto* workspace=context->GetWorkspaceSizes(1);
 if (data==nullptr || workspace==nullptr || context->GetRawTilingData()==nullptr) return ge::GRAPH_FAILED;
 data->negativeSlope=*slope; data->totalNum=total; data->blockFactor=block; data->ubFactor=std::min(block,capacity);
 context->SetBlockDim(total==0 ? 1 : (total+block-1)/block);
 uint32_t DT_X = static_cast<uint32_t>(dtype); ASCENDC_TPL_SEL_PARAM(context, DT_X);
 context->GetRawTilingData()->SetDataSize(sizeof(LeakyreluTilingData));
 workspace[0]=0;
 return ge::GRAPH_SUCCESS;
}
static ge::graphStatus TilingParseForLeakyrelu(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
struct LeakyreluCompileInfo {};
IMPL_OP_OPTILING(Leakyrelu).Tiling(LeakyreluTilingFunc).TilingParse<LeakyreluCompileInfo>(TilingParseForLeakyrelu);
}

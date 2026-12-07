#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/softmax_tiling_data.h"
#include "../op_kernel/softmax_tiling_key.h"
#include <algorithm>
#include <limits>
namespace optiling {
static ge::graphStatus SoftmaxTilingFunc(gert::TilingContext* c) {
 if(!c || !c->GetInputShape(0) || !c->GetInputDesc(0) || !c->GetPlatformInfo()) return ge::GRAPH_FAILED;
 const auto &s=c->GetInputShape(0)->GetStorageShape();
 int64_t rank=s.GetDimNum(),dim=-1;
 if(c->GetAttrs()){auto a=c->GetAttrs()->GetAttrPointer<int64_t>(0); if(a) dim=*a;}
 if(rank<1 || rank>5 || dim < -rank || dim>=rank) return ge::GRAPH_FAILED;
 if(dim<0) dim+=rank;
 auto t=c->GetTilingData<SoftmaxTilingData>(); if(!t) return ge::GRAPH_FAILED;
 t->outer=1;t->axis=s.GetDim(dim);t->inner=1;t->totalNum=1;
 for(int64_t i=0;i<rank;++i){int64_t d=s.GetDim(i);
  if(d<=0 || t->totalNum>std::numeric_limits<int64_t>::max()/d) return ge::GRAPH_FAILED;
  t->totalNum*=d;if(i<dim)t->outer*=d;if(i>dim)t->inner*=d;
 }
 t->ubFactor=4096;int64_t tasks=t->outer*((t->inner+4095)/4096);
 platform_ascendc::PlatformAscendC platform(c->GetPlatformInfo());
 int64_t cores=std::max<int64_t>(1,platform.GetCoreNumAiv());cores=std::min(cores,tasks);
 t->blockFactor=(tasks+cores-1)/cores;c->SetBlockDim(cores);
 auto dtype=c->GetInputDesc(0)->GetDataType();
 if(dtype==ge::DT_FLOAT16)c->SetTilingKey(GET_TPL_TILING_KEY(0));
 else if(dtype==ge::DT_FLOAT)c->SetTilingKey(GET_TPL_TILING_KEY(1));
 else if(dtype==ge::DT_BF16)c->SetTilingKey(GET_TPL_TILING_KEY(2));
 else return ge::GRAPH_FAILED;
 auto ws=c->GetWorkspaceSizes(1);if(!ws)return ge::GRAPH_FAILED;ws[0]=0;return ge::GRAPH_SUCCESS;
}
struct SoftmaxCompileInfo {};
static ge::graphStatus Parse(gert::TilingParseContext*){return ge::GRAPH_SUCCESS;}
IMPL_OP_OPTILING(Softmax).Tiling(SoftmaxTilingFunc).TilingParse<SoftmaxCompileInfo>(Parse);
}

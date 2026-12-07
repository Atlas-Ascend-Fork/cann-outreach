#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/softmax_tiling_data.h"
#include "../op_kernel/softmax_tiling_key.h"
#include <algorithm>
#include <limits>
namespace optiling {
static ge::graphStatus SoftmaxTilingFunc(gert::TilingContext* context) {
 const auto* input=context->GetInputShape(0);
 const auto* desc=context->GetInputDesc(0);
 auto* data=context->GetTilingData<SoftmaxTilingData>();
 auto* platform=context->GetPlatformInfo();
 if(!input||!desc||!data||!platform)return ge::GRAPH_FAILED;
 const auto& shape=input->GetStorageShape();
 int64_t rank=shape.GetDimNum(),dim=-1;
 if(context->GetAttrs() && context->GetAttrs()->GetInt(0))dim=*context->GetAttrs()->GetInt(0);
 if(dim<0)dim+=rank;
 if(rank<1||dim<0||dim>=rank)return ge::GRAPH_FAILED;
 data->outer=1; data->inner=1; data->axis=shape.GetDim(dim);
 int64_t total=1;
 for(int64_t i=0;i<rank;++i){
  int64_t n=shape.GetDim(i);
  if(n<=0||total>std::numeric_limits<int64_t>::max()/n)return ge::GRAPH_FAILED;
  total*=n;
  if(i<dim)data->outer*=n;
  if(i>dim)data->inner*=n;
 }
 data->tile=data->inner==1?(data->axis==2?4096:8192):256;
 if(data->inner>1){
  int64_t align=desc->GetDataType()==ge::DT_FLOAT?8:16;
  int64_t cachedTile=(8192/data->axis)/align*align;
  if(cachedTile>=align)data->tile=std::min<int64_t>(256,cachedTile);
 }
 data->tasks=data->outer*((data->inner+data->tile-1)/data->tile);
 if(data->inner==1 && data->axis==2)data->tasks=(data->outer*2+data->tile-1)/data->tile;
 auto p=platform_ascendc::PlatformAscendC(platform);
 uint32_t cores=p.GetCoreNumAiv();
 if(!cores)return ge::GRAPH_FAILED;
 context->SetBlockDim(std::min<int64_t>(cores,data->tasks));
 auto* ws=context->GetWorkspaceSizes(1);
 if(!ws)return ge::GRAPH_FAILED;
 ws[0]=0;
 if(desc->GetDataType()==ge::DT_FLOAT16)context->SetTilingKey(GET_TPL_TILING_KEY(0));
 else if(desc->GetDataType()==ge::DT_FLOAT)context->SetTilingKey(GET_TPL_TILING_KEY(1));
 else if(desc->GetDataType()==ge::DT_BF16)context->SetTilingKey(GET_TPL_TILING_KEY(2));
 else return ge::GRAPH_FAILED;
 return ge::GRAPH_SUCCESS;
}
static ge::graphStatus Parse(gert::TilingParseContext*){return ge::GRAPH_SUCCESS;}
struct SoftmaxCompileInfo {};
IMPL_OP_OPTILING(Softmax).Tiling(SoftmaxTilingFunc).TilingParse<SoftmaxCompileInfo>(Parse);
}

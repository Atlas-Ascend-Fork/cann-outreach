/*!
 * \file silu_tiling.cpp
  * \brief Silu 算子 Tiling 实现
   */

   #include "register/op_def_registry.h"
   #include "op_common/log/log.h"
   #include "op_common/op_host/util/math_util.h"
   #include "op_common/op_host/util/platform_util.h"
   #include "../op_kernel/silu_tiling_data.h"
   #include "../op_kernel/silu_tiling_key.h"

   namespace optiling {

   using Ops::Base::CeilDiv;
   using Ops::Base::CeilAlign;
   using Ops::Base::FloorDiv;
   using Ops::Base::FloorAlign;
   using Ops::Base::GetUbBlockSize;

   constexpr uint32_t WS_SYS_SIZE = 0U;
   constexpr int64_t ALIGN_ELEMS = 32;
   constexpr int64_t QUEUE_NUM = 2;
   constexpr int64_t BUFFER_NUM = 2;

   static const gert::Shape g_vec_1_shape = {1};

   static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape) {
       if (in_shape.GetDimNum() == 0) {
               return g_vec_1_shape;
                   }
                       return in_shape;
                       }

                       static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
                       {
                           fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
                               OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
                                   auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
                                       coreNum = ascendcPlatform.GetCoreNumAiv();
                                           OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
                                               ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
                                                   OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
                                                       return ge::GRAPH_SUCCESS;
                                                       }

                                                       static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
                                                       {
                                                           size_t* currentWorkspace = context->GetWorkspaceSizes(1);
                                                               OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
                                                                   currentWorkspace[0] = WS_SYS_SIZE;
                                                                       return ge::GRAPH_SUCCESS;
                                                                       }

                                                                       static ge::graphStatus SiluTilingFunc(gert::TilingContext* context)
                                                                       {
                                                                           uint64_t ubSize = 0;
                                                                               int64_t coreNum = 0;
                                                                                   OP_CHECK_IF(
                                                                                           GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                                                                                                   OP_LOGE(context, "GetPlatformInfo error"),
                                                                                                           return ge::GRAPH_FAILED);

                                                                                                               OP_CHECK_IF(
                                                                                                                       GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                                                                                                                               OP_LOGE(context, "GetWorkspaceSize error"),
                                                                                                                                       return ge::GRAPH_FAILED);

                                                                                                                                           SiluTilingData* tiling = context->GetTilingData<SiluTilingData>();
                                                                                                                                               OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

                                                                                                                                                   auto inputDesc = context->GetInputDesc(0);
                                                                                                                                                       OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
                                                                                                                                                           ge::DataType dtype = inputDesc->GetDataType();
                                                                                                                                                               int64_t typeSize = 4;
                                                                                                                                                                   uint64_t tilingKey = 0;
    if (dtype == ge::DT_FLOAT16) {
        typeSize = 2;
        tilingKey = GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_0);
    } else if (dtype == ge::DT_FLOAT) {
        typeSize = 4;
        tilingKey = GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_1);
    } else {
        OP_LOGE(context, "Silu only supports float16/float32");
        return ge::GRAPH_FAILED;
    }

    const gert::StorageShape* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const gert::Shape& shape = EnsureNotScalar(inputShape->GetStorageShape());
                                                                                                                                                                                                                                           int64_t totalNum = 1;
                                                                                                                                                                                                                                               for (size_t i = 0; i < shape.GetDimNum(); ++i) {
                                                                                                                                                                                                                                                       int64_t dim = shape.GetDim(i);
                                                                                                                                                                                                                                                               OP_CHECK_IF(dim < 0, OP_LOGE(context, "dynamic shape is not supported"), return ge::GRAPH_FAILED);
                                                                                                                                                                                                                                                                       totalNum *= dim;
                                                                                                                                                                                                                                                                           }

                                                                                                                                                                                                                                                                               if (totalNum == 0) {
                                                                                                                                                                                                                                                                                       tiling->totalNum = 0;
                                                                                                                                                                                                                                                                                               tiling->blockFactor = ALIGN_ELEMS;
                                                                                                                                                                                                                                                                                                       tiling->ubFactor = ALIGN_ELEMS;
                                                                                                                                                                                                                                                                                                               context->SetBlockDim(1);
                                                                                                                                                                                                                                                                                                                       context->SetTilingKey(tilingKey);
                                                                                                                                                                                                                                                                                                                               return ge::GRAPH_SUCCESS;
                                                                                                                                                                                                                                                                                                                                   }

                                                                                                                                                                                                                                                                                                                                       int64_t blockDim = coreNum;
                                                                                                                                                                                                                                                                                                                                           int64_t maxUsefulBlocks = CeilDiv(totalNum, ALIGN_ELEMS);
                                                                                                                                                                                                                                                                                                                                               if (blockDim > maxUsefulBlocks) {
                                                                                                                                                                                                                                                                                                                                                       blockDim = maxUsefulBlocks;
                                                                                                                                                                                                                                                                                                                                                           }
                                                                                                                                                                                                                                                                                                                                                               if (blockDim < 1) {
                                                                                                                                                                                                                                                                                                                                                                       blockDim = 1;
                                                                                                                                                                                                                                                                                                                                                                           }

                                                                                                                                                                                                                                                                                                                                                                               int64_t blockFactor = CeilAlign(CeilDiv(totalNum, blockDim), ALIGN_ELEMS);
                                                                                                                                                                                                                                                                                                                                                                                   int64_t ubFactor = static_cast<int64_t>(
                                                                                                                                                                                                                                                                                                                                                                                           ubSize / static_cast<uint64_t>(QUEUE_NUM * BUFFER_NUM * typeSize));
                                                                                                                                                                                                                                                                                                                                                                                               ubFactor = FloorAlign(ubFactor, ALIGN_ELEMS);
                                                                                                                                                                                                                                                                                                                                                                                                   OP_CHECK_IF(ubFactor < ALIGN_ELEMS, OP_LOGE(context, "UB is too small"), return ge::GRAPH_FAILED);
                                                                                                                                                                                                                                                                                                                                                                                                       if (ubFactor > blockFactor) {
                                                                                                                                                                                                                                                                                                                                                                                                               ubFactor = blockFactor;
                                                                                                                                                                                                                                                                                                                                                                                                                   }

                                                                                                                                                                                                                                                                                                                                                                                                                       tiling->totalNum = totalNum;
                                                                                                                                                                                                                                                                                                                                                                                                                           tiling->blockFactor = blockFactor;
                                                                                                                                                                                                                                                                                                                                                                                                                               tiling->ubFactor = ubFactor;

                                                                                                                                                                                                                                                                                                                                                                                                                                   context->SetBlockDim(static_cast<uint32_t>(blockDim));
                                                                                                                                                                                                                                                                                                                                                                                                                                       context->SetTilingKey(tilingKey);
                                                                                                                                                                                                                                                                                                                                                                                                                                           return ge::GRAPH_SUCCESS;
                                                                                                                                                                                                                                                                                                                                                                                                                                           }

                                                                                                                                                                                                                                                                                                                                                                                                                                           static ge::graphStatus TilingParseForSilu([[maybe_unused]] gert::TilingParseContext* context)
                                                                                                                                                                                                                                                                                                                                                                                                                                           {
                                                                                                                                                                                                                                                                                                                                                                                                                                               return ge::GRAPH_SUCCESS;
                                                                                                                                                                                                                                                                                                                                                                                                                                               }

                                                                                                                                                                                                                                                                                                                                                                                                                                               struct SiluCompileInfo {};

                                                                                                                                                                                                                                                                                                                                                                                                                                               IMPL_OP_OPTILING(Silu).Tiling(SiluTilingFunc).TilingParse<SiluCompileInfo>(TilingParseForSilu);

                                                                                                                                                                                                                                                                                                                                                                                                                                               } // namespace optiling
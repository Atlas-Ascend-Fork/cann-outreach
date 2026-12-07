  /*!
   * \file logaddexp_tiling.cpp
   * \brief Logaddexp 算子 Tiling 实现
   */
  
  #include "register/op_def_registry.h"
  #include "graph/types.h"
  #include "op_common/log/log.h"
  #include "op_common/op_host/util/math_util.h"
  #include "op_common/op_host/util/platform_util.h"
  #include "../op_kernel/logaddexp_tiling_data.h"
  #include "../op_kernel/logaddexp_tiling_key.h"

  namespace optiling {

  using Ops::Base::CeilDiv;
  using Ops::Base::CeilAlign;
  using Ops::Base::FloorDiv;
  using Ops::Base::FloorAlign;
  using Ops::Base::GetUbBlockSize;

  constexpr uint32_t WS_SYS_SIZE = 0U;
  constexpr int64_t TYPE_SIZE = 4;
  constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
  constexpr int64_t UB_BLOCK_SIZE = 32;
  // 与 kernel 中 QUEUE 数量对应：x、y、z 三组队列(每组双缓冲) + 1 份计算临时 buffer
  constexpr int64_t QUEUE_NUM = 3;
  constexpr int64_t BUFFER_NUM = 2;
  constexpr int64_t TEMP_BUF_NUM = 1;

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

  static ge::graphStatus LogaddexpTilingFunc(gert::TilingContext* context)
  {
      uint64_t ubSize;
      int64_t coreNum;
      OP_CHECK_IF(
          GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
          OP_LOGE(context, "GetPlatformInfo error"),
          return ge::GRAPH_FAILED);

      OP_CHECK_IF(
          GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
          OP_LOGE(context, "GetWorkspaceSize error"),
          return ge::GRAPH_FAILED);

      LogaddexpTilingData* tiling = context->GetTilingData<LogaddexpTilingData>();
      OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

      auto xShapePtr = context->GetInputShape(0);
      OP_CHECK_NULL_WITH_CONTEXT(context, xShapePtr);
      const gert::Shape& xShape = EnsureNotScalar(xShapePtr->GetStorageShape());
      int64_t totalNum = 1;
      for (size_t i = 0; i < xShape.GetDimNum(); ++i) {
          totalNum *= xShape.GetDim(i);
      }

      auto inputDesc = context->GetInputDesc(0);
      int64_t typeSize = (inputDesc != nullptr) ? static_cast<int64_t>(ge::GetSizeByDataType(inputDesc->GetDataType()))
                                                : TYPE_SIZE;
      if (typeSize <= 0) {
          typeSize = TYPE_SIZE;
      }
      const int64_t alignElems = UB_BLOCK_SIZE / typeSize;

      tiling->totalNum = totalNum;

      if (totalNum <= 0) {
          tiling->blockFactor = 0;
          tiling->ubFactor = 0;
          context->SetBlockDim(1);
      } else {
          // 多核切分：按 32B 对齐，保证每个核的起始地址天然对齐
          int64_t blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), alignElems);
          int64_t usedCoreNum = CeilDiv(totalNum, blockFactor);
          if (usedCoreNum > coreNum) {
              usedCoreNum = coreNum;
          }
          // UB 分块：三组队列(双缓冲) + 一份计算临时 buffer；预留 1/8 UB 余量，
          // 在保证不越界的前提下尽量增大单次搬运长度，减少 DMA 次数
          int64_t perElemBytes = (QUEUE_NUM * BUFFER_NUM + TEMP_BUF_NUM) * typeSize;
          int64_t usableUb = static_cast<int64_t>(ubSize) - static_cast<int64_t>(ubSize) / 8;
          int64_t maxUbFactor = FloorAlign(FloorDiv(usableUb, perElemBytes), alignElems);
          if (maxUbFactor < alignElems) {
              maxUbFactor = alignElems;
          }
          int64_t ubFactor = (maxUbFactor < blockFactor) ? maxUbFactor : blockFactor;
          if (ubFactor < alignElems) {
              ubFactor = alignElems;
          }

          tiling->blockFactor = blockFactor;
          tiling->ubFactor = ubFactor;
          context->SetBlockDim(usedCoreNum);
      }

      // 根据输入 dtype 选择 tilingKey
      uint64_t tilingKey;
      if (inputDesc != nullptr && (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
          tilingKey = GET_TPL_TILING_KEY(LOGADDEXP_TPL_SCH_MODE_0);
      } else {
          tilingKey = GET_TPL_TILING_KEY(LOGADDEXP_TPL_SCH_MODE_1);
      }
      context->SetTilingKey(tilingKey);
      return ge::GRAPH_SUCCESS;
  }

  static ge::graphStatus TilingParseForLogaddexp([[maybe_unused]] gert::TilingParseContext* context)
  {
      return ge::GRAPH_SUCCESS;
  }

  struct LogaddexpCompileInfo {};

  IMPL_OP_OPTILING(Logaddexp).Tiling(LogaddexpTilingFunc).TilingParse<LogaddexpCompileInfo>(TilingParseForLogaddexp);

  } // namespace optiling
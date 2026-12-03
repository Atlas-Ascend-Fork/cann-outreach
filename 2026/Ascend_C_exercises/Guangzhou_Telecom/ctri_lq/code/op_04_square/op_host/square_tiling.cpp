/*!
   * \file square_tiling.cpp
   * \brief Square 算子 Tiling 实现
   */

  #include "register/op_def_registry.h"
  #include "op_common/log/log.h"
  #include "op_common/op_host/util/math_util.h"
  #include "op_common/op_host/util/platform_util.h"
  #include "../op_kernel/square_tiling_data.h"
  #include "../op_kernel/square_tiling_key.h"

  namespace optiling {

  using Ops::Base::CeilDiv;
  using Ops::Base::CeilAlign;
  using Ops::Base::FloorDiv;
  using Ops::Base::FloorAlign;
  using Ops::Base::GetUbBlockSize;

  constexpr uint32_t WS_SYS_SIZE = 0U;
  constexpr int64_t TYPE_SIZE = 4;
  // 1 路输入 + 1 路输出，均为双缓冲，共占用 4 块 UB buffer
  constexpr int64_t BUFFER_TENSOR_COUNT = 4;

  static const gert::Shape g_vec_1_shape = {1};

  static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape) {
      if (in_shape.GetDimNum() == 0) {
          return g_vec_1_shape;
      }
      return in_shape;
  }

  static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& 
  coreNum)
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

  static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t& totalNum, 
  ge::DataType& dataType)
  {
      // 获取输入 shape，标量按 {1} 处理，totalNum 为元素总数
      auto inputX = context->GetInputShape(0);
      OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
      totalNum = EnsureNotScalar(inputX->GetStorageShape()).GetShapeSize();

      // 校验数据类型，仅支持 float32 / float16
      auto inputDesc = context->GetInputDesc(0);
      OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
      dataType = inputDesc->GetDataType();
      OP_CHECK_IF(
          dataType != ge::DT_FLOAT && dataType != ge::DT_FLOAT16,
          OP_LOGE(context, "Square: unsupported dtype %d", static_cast<int32_t>(dataType)),
          return ge::GRAPH_FAILED);
      return ge::GRAPH_SUCCESS;
  }

  static ge::graphStatus SquareTilingFunc(gert::TilingContext* context)
  {
      uint64_t ubSize;
      int64_t coreNum;
      OP_CHECK_IF(
          GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
          OP_LOGE(context, "GetPlatformInfo error"),
          return ge::GRAPH_FAILED);

      int64_t totalNum = 0;
      ge::DataType dataType = ge::DT_FLOAT;
      OP_CHECK_IF(
          GetShapeAttrsInfo(context, totalNum, dataType) != ge::GRAPH_SUCCESS,
          OP_LOGE(context, "GetShapeAttrsInfo error"),
          return ge::GRAPH_FAILED);

      OP_CHECK_IF(
          GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
          OP_LOGE(context, "GetWorkspaceSize error"),
          return ge::GRAPH_FAILED);

      SquareTilingData* tiling = context->GetTilingData<SquareTilingData>();
      OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

      int64_t typeSize = (dataType == ge::DT_FLOAT) ? TYPE_SIZE : (TYPE_SIZE / 2);
      int64_t ubBlockSize = Ops::Base::GetUbBlockSize(context); // 32B 对齐块大小
      tiling->totalNum = totalNum;

      if (totalNum == 0) {
          // 空 Tensor：不启动计算，buffer 仍保持非零避免 InitBuffer 失败
          tiling->blockFactor = 1;
          tiling->ubFactor = 1;
          context->SetBlockDim(1);
      } else {
          // 多核切分：均分后按 UB 块粒度对齐，blockFactor 为每核处理的元素数
          tiling->blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), ubBlockSize);
          int64_t usedCoreNum = CeilDiv(totalNum, tiling->blockFactor);

          // UB 切分：按类型大小与 buffer 数量计算单次循环可处理的元素数
          int64_t ubFactor = FloorAlign(
              FloorDiv(static_cast<int64_t>(ubSize) / typeSize, BUFFER_TENSOR_COUNT), ubBlockSize);
          if (ubFactor < 1) {
              ubFactor = 1;
          }
          if (ubFactor > tiling->blockFactor) {
              ubFactor = tiling->blockFactor;
          }
          tiling->ubFactor = ubFactor;
  
          context->SetBlockDim(usedCoreNum);
      }

      // 根据输入 dtype 选择 tilingKey
      uint64_t tilingKey;
      auto inputDesc = context->GetInputDesc(0);
      if (inputDesc != nullptr && (inputDesc->GetDataType() == ge::DT_FLOAT16 ||
  inputDesc->GetDataType() == ge::DT_BF16)) {
          tilingKey = GET_TPL_TILING_KEY(SQUARE_TPL_SCH_MODE_0);
      } else {
          tilingKey = GET_TPL_TILING_KEY(SQUARE_TPL_SCH_MODE_1);
      }
      context->SetTilingKey(tilingKey);
      return ge::GRAPH_SUCCESS;
  }

  static ge::graphStatus TilingParseForSquare([[maybe_unused]] gert::TilingParseContext* context)
  {
      return ge::GRAPH_SUCCESS;
  }

  struct SquareCompileInfo {};

   IMPL_OP_OPTILING(Square).Tiling(SquareTilingFunc).TilingParse<SquareCompileInfo>(TilingParseForSquare);

  } // namespace optiling


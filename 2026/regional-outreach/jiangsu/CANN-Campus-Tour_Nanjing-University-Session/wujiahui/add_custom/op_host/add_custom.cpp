// =============================================================================
// add_custom 算子 host 侧实现
//
//   功能 : z = x + y（逐元素加法）
//   shape: 2D [N2, N1]
//   类型 : float16 (half)
//   格式 : ND
//
// 本文件包含两部分：
//   [A] 算子原型注册（REGISTER_OP）—— 属于"脚手架"。
//       说明：CANN 各版本 msopgen 生成的注册形式可能略有差异（例如部分版本使用
//       OpDef/OP_ADD 风格）。最稳妥的做法是用 msopgen 生成工程后，保留生成好的
//       注册代码，仅替换/补充下面的 [B] TilingFunc 与 add_custom_tiling.h。
//       此处给出 [A] 仅为完整参考。
//   [B] Tiling 计算（optiling::TilingFunc）—— 核心逻辑，开发者需要实现的部分。
//       TilingFunc 通过命名约定（namespace optiling 下的 TilingFunc）被框架自动
//       发现并挂接到 AddCustom 算子。
// =============================================================================

#include "register/op_defining.h"
#include "register/op_params.h"
#include "graph/ge_tensor.h"
#include "graph/ge_tensor_utils.h"
#include "tiling/platform/platform.h"

#include "add_custom_tiling.h"

// =============================================================================
// [A] 算子原型注册（参考；正式工程以 msopgen 生成为准）
// =============================================================================
namespace ge {

REGISTER_OP(AddCustom)
    .INPUT(x)
    .DESC("x: 2D tensor [N2, N1], float16, ND format")
    .REQUIRED()
    .INPUT(y)
    .DESC("y: 2D tensor [N2, N1], float16, ND format")
    .REQUIRED()
    .OUTPUT(z)
    .DESC("z: 2D tensor [N2, N1], float16, ND format, z = x + y")
    .REQUIRED()
    .PARSE(AddCustomParser);

// 输入/输出解析器：此处仅做最基本的成功返回。
// 如需校验属性或更细的约束，可在 Parse 中读取 opParams 并返回错误码。
class AddCustomParser : public OpDefParser {
 public:
  Status Parse(const op::op_params &opParams) override {
    return ge::SUCCESS;
  }
};

}  // namespace ge

// =============================================================================
// [B] Tiling 计算（核心）
// =============================================================================
namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext *context) {
  TilingData tiling;

  // 输入 x 的总元素数。2D [N2, N1] -> GetShapeSize() 返回 N2 * N1。
  uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();

  // 参与计算的 AICore 核数。一般取硬件核数，按核切分数据以并行加速。
  uint32_t coreNum = context->GetPlatformInfo().GetCoreNum();
  if (coreNum == 0) {
    coreNum = 1;
  }

  // blockDim = 核数；kernel 侧据此通过 GetBlockNum()/GetBlockIdx() 完成多核切分。
  context->SetBlockDim(coreNum);

  // 写入 TilingData 并序列化到 TilingContext。
  tiling.set_totalLength(totalLength);
  tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                      context->GetRawTilingData()->GetCapacity());
  context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

  // 本算子逐元素计算，不需要额外 workspace。
  size_t *currentWorkspace = context->GetWorkspaceSizes(1);
  currentWorkspace[0] = 0;

  return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

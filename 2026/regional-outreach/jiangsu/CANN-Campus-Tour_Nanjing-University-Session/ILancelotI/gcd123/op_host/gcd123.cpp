// Gcd123 operator host side: op definition, shape/dtype inference and tiling.
//
// out = gcd(self, other), elementwise over the broadcasted shape.
//
// The operator is split into three conceptual layers:
//   1. op definition  -- declares two fp16 ND inputs and one fp16 ND output;
//   2. inference      -- numpy-style right-aligned broadcast, output dtype
//                        follows the first input;
//   3. tiling         -- collapses the broadcast problem into
//                        out = outerCount blocks x inner contiguous elements,
//                        and sizes the UB buffers used by the kernel.
#include <algorithm>
#include <cstdint>

#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "gcd123_tiling.h"

namespace {

constexpr int32_t kDims = 4;
// Bytes of UB taken by one output element in the kernel: six fp32 work buffers,
// one int32 scratch, one mask byte and two fp16 staging buffers.
constexpr uint32_t kUbBytesPerElem = 6 * 4 + 4 + 1 + 2 * 2;
constexpr uint64_t kUbBudgetCap = 96 * 1024;
constexpr uint32_t kMaxChunkElems = 16384;

// Right-aligns a shape onto kDims by prepending ones; ranks above kDims are
// rejected because the tiling/kernel mapping is defined for 4D at most.
bool PadShape(const gert::Shape& shape, uint32_t (&padded)[kDims]) {
  const size_t rank = shape.GetDimNum();
  if (rank > static_cast<size_t>(kDims)) {
    return false;
  }
  for (int32_t i = 0; i < kDims; ++i) {
    padded[i] = 1;
  }
  for (size_t i = 0; i < rank; ++i) {
    const int64_t dim = shape.GetDim(i);
    if (dim < 0) {
      return false;  // dynamic shapes are not supported by this operator
    }
    padded[kDims - static_cast<int32_t>(rank) + static_cast<int32_t>(i)] =
        static_cast<uint32_t>(dim);
  }
  return true;
}

ge::graphStatus InferShapeGcd123(gert::InferShapeContext* context) {
  const gert::Shape* s0 = context->GetInputShape(0);
  const gert::Shape* s1 = context->GetInputShape(1);
  gert::Shape* out = context->GetOutputShape(0);
  if (s0 == nullptr || s1 == nullptr || out == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const int64_t rank = static_cast<int64_t>(std::max(s0->GetDimNum(), s1->GetDimNum()));
  if (rank > kDims) {
    return ge::GRAPH_FAILED;
  }
  out->SetDimNum(static_cast<size_t>(rank));
  for (int64_t i = 0; i < rank; ++i) {
    const int64_t d0 = (i + static_cast<int64_t>(s0->GetDimNum()) >= rank)
                           ? s0->GetDim(i + static_cast<int64_t>(s0->GetDimNum()) - rank)
                           : 1;
    const int64_t d1 = (i + static_cast<int64_t>(s1->GetDimNum()) >= rank)
                           ? s1->GetDim(i + static_cast<int64_t>(s1->GetDimNum()) - rank)
                           : 1;
    if (d0 != d1 && d0 != 1 && d1 != 1) {
      return ge::GRAPH_FAILED;
    }
    out->SetDim(static_cast<size_t>(i), std::max(d0, d1));
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeGcd123(gert::InferDataTypeContext* context) {
  return context->SetOutputDataType(0, context->GetInputDataType(0));
}

}  // namespace

namespace ops {

class Gcd123 : public OpDef {
 public:
  explicit Gcd123(const char* name) : OpDef(name) {
    this->Input("self")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("other")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->Output("out")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});

    this->AICore().AddConfig("ascend910b").AddConfig("ascend910_93");
  }
};

OP_ADD(Gcd123);

// Registered here, inside namespace ops, so the macro sees the bare class name.
IMPL_OP_INFERSHAPE(Gcd123)
    .InferShape(InferShapeGcd123)
    .InferDataType(InferDataTypeGcd123);

}  // namespace ops

namespace optiling {

ge::graphStatus TilingFunc(gert::TilingContext* context) {
  Gcd123TilingData* tiling = context->GetTilingData<Gcd123TilingData>();
  const gert::StorageShape* in0 = context->GetInputShape(0);
  const gert::StorageShape* in1 = context->GetInputShape(1);
  size_t* workspace = context->GetWorkspaceSizes(1);
  if (tiling == nullptr || in0 == nullptr || in1 == nullptr || workspace == nullptr) {
    return ge::GRAPH_FAILED;
  }
  workspace[0] = 0;

  uint32_t s0[kDims] = {1, 1, 1, 1};
  uint32_t s1[kDims] = {1, 1, 1, 1};
  if (!PadShape(in0->GetStorageShape(), s0) || !PadShape(in1->GetStorageShape(), s1)) {
    return ge::GRAPH_FAILED;
  }

  uint32_t outShape[kDims] = {1, 1, 1, 1};
  uint64_t totalElems = 1;
  for (int32_t k = 0; k < kDims; ++k) {
    if (s0[k] != s1[k] && s0[k] != 1 && s1[k] != 1) {
      return ge::GRAPH_FAILED;
    }
    outShape[k] = std::max(s0[k], s1[k]);
    totalElems *= outShape[k];
  }

  if (totalElems > 0xFFFFFFFFULL) {
    return ge::GRAPH_FAILED;  // tiling offsets are 32-bit element indices
  }
  for (int32_t k = 0; k < kDims; ++k) {
    tiling->outShape[k] = outShape[k];
  }

  if (totalElems == 0) {
    tiling->inner = 1;
    tiling->segsPerBlock = 0;
    tiling->totalSegs = 0;
    tiling->segPerCore = 0;
    tiling->leadingDims = 0;
    tiling->chunkElems = 1;
    for (int32_t k = 0; k < kDims; ++k) {
      tiling->stride0[k] = 0;
      tiling->stride1[k] = 0;
    }
    context->SetBlockDim(1);
    return ge::GRAPH_SUCCESS;
  }

  // Largest trailing run of output dims on which an input strides exactly like
  // the output, i.e. the contiguous segment the kernel can copy in one shot.
  const uint32_t* inShapes[2] = {s0, s1};
  uint32_t run[2] = {1, 1};
  uint32_t runDims[2] = {0, 0};
  for (int32_t p = 0; p < 2; ++p) {
    for (int32_t k = kDims - 1; k >= 0; --k) {
      if (inShapes[p][k] != outShape[k]) {
        break;
      }
      run[p] *= outShape[k];
      runDims[p] += 1;
    }
  }

  // inner is the shorter of the two runs, so both inputs stay contiguous on
  // every block the kernel copies; outerCount blocks then cover the tensor.
  const uint32_t inner = std::min(run[0], run[1]);
  const uint32_t coveredDims = (run[0] <= run[1]) ? runDims[0] : runDims[1];
  const uint32_t leadingDims = static_cast<uint32_t>(kDims) - coveredDims;
  const uint32_t outerCount = static_cast<uint32_t>(totalElems / inner);

  // Source stride per output dim, in input elements; a broadcast dim maps to 0.
  uint32_t stride[2][kDims];
  for (int32_t p = 0; p < 2; ++p) {
    uint32_t acc = 1;
    for (int32_t k = kDims - 1; k >= 0; --k) {
      stride[p][k] = (inShapes[p][k] == 1) ? 0U : acc;
      acc *= inShapes[p][k];
    }
  }

  platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
  uint32_t coreNum = platform.GetCoreNumAiv();
  if (coreNum == 0) {
    coreNum = 1;
  }
  uint64_t ubSize = 0;
  platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
  uint64_t ubBudget = std::min<uint64_t>(ubSize / 2, kUbBudgetCap);
  uint32_t maxChunk = static_cast<uint32_t>(ubBudget / kUbBytesPerElem);
  maxChunk = std::min(std::max<uint32_t>(maxChunk, 1U), kMaxChunkElems);
  const uint32_t chunkElems = std::min(inner, maxChunk);

  // A block is walked in `chunkElems`-sized segments. Segments are the unit of
  // work handed to AI cores: splitting inside a block is valid because a block
  // is contiguous on both sides, so even a non-broadcast elementwise tensor
  // (one single block) is spread across the whole machine.
  const uint32_t segsPerBlock = (inner + chunkElems - 1) / chunkElems;
  const uint32_t totalSegs = outerCount * segsPerBlock;
  uint32_t blockDim = std::min(coreNum, totalSegs);
  blockDim = std::max<uint32_t>(blockDim, 1U);
  const uint32_t segPerCore = (totalSegs + blockDim - 1) / blockDim;

  tiling->inner = inner;
  tiling->segsPerBlock = segsPerBlock;
  tiling->totalSegs = totalSegs;
  tiling->segPerCore = segPerCore;
  tiling->leadingDims = leadingDims;
  tiling->chunkElems = chunkElems;
  for (int32_t k = 0; k < kDims; ++k) {
    tiling->stride0[k] = stride[0][k];
    tiling->stride1[k] = stride[1][k];
  }

  context->SetBlockDim(blockDim);
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Gcd123).Tiling(TilingFunc);

}  // namespace optiling

// Copyright (c) 2026 Huawei Technologies Co., Ltd.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// add_custom 算子 OpDef 实现：shape / 数据类型 / 数据格式推导

#include "add_custom_tiling.h"

#include <cstdint>

#include "op_api.h"
#include "op_def.h"
#include "op_def_utils.h"

using namespace add_custom_tiling;

class AddCustomOpDef : public OpDef {
 public:
  explicit AddCustomOpDef(const char *name) : OpDef(name) {}
  ~AddCustomOpDef() override = default;

  // 输出 shape 与输入 x 一致（要求 x、y 均为 2 维且 shape 相同）
  Status InferShape(const OpDefContext &context) override {
    const auto &xParam = context.InputParam(0);
    const auto &yParam = context.InputParam(1);
    const auto &xShape = xParam.GetShape();
    const auto &yShape = yParam.GetShape();

    if (xShape.GetDimNum() != RANK || yShape.GetDimNum() != RANK) {
      return Status::FAILED;
    }
    for (int32_t i = 0; i < RANK; ++i) {
      if (xShape.GetDim(i) != yShape.GetDim(i)) {
        return Status::FAILED;
      }
    }

    ge::Shape outShape(RANK);
    for (int32_t i = 0; i < RANK; ++i) {
      outShape.SetDim(i, xShape.GetDim(i));
    }
    context.OutputParam(0).SetShape(outShape);
    return Status::SUCCESS;
  }

  // 输入输出数据类型：float16
  Status InferDataType(const OpDefContext &context) override {
    if (context.InputParam(0).GetDataType() != ge::DT_FLOAT16 ||
        context.InputParam(1).GetDataType() != ge::DT_FLOAT16) {
      return Status::FAILED;
    }
    context.OutputParam(0).SetDataType(ge::DT_FLOAT16);
    return Status::SUCCESS;
  }

  // 数据格式：ND
  Status InferFormat(const OpDefContext &context) override {
    context.OutputParam(0).SetFormat(ge::FORMAT_ND);
    return Status::SUCCESS;
  }
};

REGISTER_OP(AddCustomOpDef)
    ("x")
    ("y")
    ("z");

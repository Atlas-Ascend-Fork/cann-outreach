/**
 * @file add_custom.cpp
 * @brief add_custom 算子 host 侧实现 (opapi C++ 接口)
 *
 * 算子功能: z = x + y (逐元素加法)
 * 输入: x, y — 2 维张量, 数据类型 float16, 数据格式 ND
 * 输出: z    — 2 维张量, 数据类型 float16, 数据格式 ND, shape 与 x 一致
 */

#include <cstdint>
#include <string>
#include <vector>

#include "opapi/op_api.h"
#include "add_custom_tiling.h"

namespace optiling {

class AddCustom : public opapi::OpDef {
 public:
  explicit AddCustom(const std::string &op_name) : opapi::OpDef(op_name) {}
  ~AddCustom() override = default;

 private:
  // 输出 shape 推导: 与输入 x 一致 (逐元素运算要求 x、y shape 相同)
  bool InferShape(const std::vector<opapi::Shape> &inputs,
                  std::vector<opapi::Shape> &outputs) override {
    OP_API_CHECK(inputs.size() == 2, ERROR_PARAM, "输入数量必须为 2, 实际为 %zu", inputs.size());
    OP_API_CHECK(outputs.size() == 1, ERROR_PARAM, "输出数量必须为 1, 实际为 %zu", outputs.size());
    OP_API_CHECK(inputs[0].size() == 2, ERROR_SHAPE, "仅支持 2 维输入, 实际维度为 %zu",
                 inputs[0].size());
    OP_API_CHECK(inputs[0] == inputs[1], ERROR_SHAPE, "输入 x 与 y 的 shape 不一致");
    outputs[0] = inputs[0];
    return true;
  }

  // 输出数据类型推导: 与输入 x 一致, 本算子仅支持 float16
  bool InferDataType(const std::vector<opapi::DataType> &inputs,
                     std::vector<opapi::DataType> &outputs) override {
    OP_API_CHECK(inputs.size() == 2, ERROR_PARAM, "输入数量必须为 2, 实际为 %zu", inputs.size());
    OP_API_CHECK(outputs.size() == 1, ERROR_PARAM, "输出数量必须为 1, 实际为 %zu", outputs.size());
    OP_API_CHECK(inputs[0] == opapi::DT_FLOAT16, ERROR_DATA_TYPE, "输入 x 仅支持 float16 数据类型");
    OP_API_CHECK(inputs[1] == opapi::DT_FLOAT16, ERROR_DATA_TYPE, "输入 y 仅支持 float16 数据类型");
    outputs[0] = inputs[0];
    return true;
  }

  // attr 检查: 本算子无自定义 attr
  bool CheckAttr() override { return true; }

  // tiling 参数检查
  bool CheckTiling(optiling::TilingData *tiling) override {
    OP_API_CHECK(tiling != nullptr, ERROR_TILING, "tiling 数据为空");
    OP_API_CHECK(tiling->blockNum > 0, ERROR_TILING, "blockNum 必须大于 0");
    OP_API_CHECK(tiling->blockDim > 0, ERROR_TILING, "blockDim 必须大于 0");
    OP_API_CHECK(tiling->totalLen > 0, ERROR_TILING, "totalLen 必须大于 0");
    return true;
  }

  // 数据格式推导: 本算子仅支持 ND 格式
  int64_t InferFormat(const opapi::Format &format) {
    OP_API_CHECK(format == opapi::FORMAT_ND, ERROR_FORMAT, "仅支持 ND 数据格式");
    return format;
  }
};

// 注册算子原型信息 (算子名: add_custom)
OP_API_REGISTER_SIMPLE(ADD_CUSTOM, AddCustom);

}  // namespace optiling

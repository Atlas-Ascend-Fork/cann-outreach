/*
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "register/op_def_registry.h"

namespace ge {

// 输出 shape 推断: z 与 x 形状相同
bool AddCustomInferShape(const ge::HostTensorDescPtrList &input, ge::HostTensorDescPtrList &output)
{
    auto outDesc = output[0];
    if (!outDesc) {
        GD_LOG_ERROR(NULL) << "outDesc is nullptr";
        return false;
    }
    if (outDesc->GetDimType() != ge::DIM_TYPE_ND) {
        GD_LOG_ERROR(NULL) << "outDesc DimType should be ND";
        return false;
    }
    if (outDesc->GetFormat() != ge::FORMAT_ND) {
        GD_LOG_ERROR(NULL) << "outDesc Format should be ND";
        return false;
    }
    auto inDesc = input[0];
    if (!inDesc) {
        GD_LOG_ERROR(NULL) << "inDesc is nullptr";
        return false;
    }
    *outDesc = *inDesc;
    return true;
}

// 输出数据类型推断: z 与 x、y 数据类型一致
bool AddCustomInferDataType(const ge::HostTensorDescPtrList &input, const ge::HostTensorPtrList &inputTensor,
                            ge::SingleDataTypeMapPtr &outputDataType)
{
    if (input.size() != 2) {
        GD_LOG_ERROR(NULL) << "input size should be 2";
        return false;
    }
    auto xType = input[0]->GetDataType();
    if (xType == ge::DT_UNDEFINED) {
        GD_LOG_ERROR(NULL) << "xType is undefined";
        return false;
    }
    auto yType = input[1]->GetDataType();
    if (yType == ge::DT_UNDEFINED) {
        GD_LOG_ERROR(NULL) << "yType is undefined";
        return false;
    }
    if (xType != yType) {
        GD_LOG_ERROR(NULL) << "xType(" << xType << ") != yType(" << yType << ")";
        return false;
    }
    outputDataType[0] = xType;
    return true;
}

namespace {
const ge::OpDefBuilder &builder =
    ge::OpDefBuilder("AddCustom")
        .Input("x")
        .Input("y")
        .Output("z")
        .InferShape(AddCustomInferShape)
        .InferDataType(AddCustomInferDataType);
}

}  // namespace ge

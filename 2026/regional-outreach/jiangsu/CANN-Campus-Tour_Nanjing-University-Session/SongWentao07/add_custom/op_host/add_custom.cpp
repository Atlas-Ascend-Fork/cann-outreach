/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧主实现
 * 
 * 该文件实现 add_custom 算子的 Host 侧逻辑，包括：
 * 1. 算子原型注册
 * 2. 输入输出 Shape 推导
 * 3. 数据类型验证
 * 4. 调用 Tiling 函数
 */

#include "add_custom_tiling.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "platform/platform_info.h"

namespace optiling {

/**
 * @brief add_custom 算子 Shape 推导函数
 * 
 * 推导规则：z = x + y，输出 Shape 与输入 Shape 相同
 * 
 * @param context 编译上下文
 * @return ge::graphSuccess 成功
 */
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    const gert::Shape* yShape = context->GetInputShape(1);
    gert::Shape* zShape = context->GetOutputShape(0);
    
    // 输出 Shape 与输入 Shape 相同
    *zShape = *xShape;
    
    return ge::graphSuccess;
}

/**
 * @brief add_custom 算子数据类型推导函数
 * 
 * 推导规则：z.dtype = x.dtype = y.dtype = DT_FLOAT16
 * 
 * @param context 编译上下文
 * @return ge::graphSuccess 成功
 */
static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    const ge::DataType xType = context->GetInputDataType(0);
    const ge::DataType yType = context->GetInputDataType(1);
    
    // 验证输入数据类型一致
    if (xType != yType) {
        return ge::graphFailed;
    }
    
    // 仅支持 float16
    if (xType != ge::DT_FLOAT16) {
        return ge::graphFailed;
    }
    
    // 输出数据类型与输入相同
    context->SetOutputDataType(0, xType);
    
    return ge::graphSuccess;
}

} // namespace optiling

// 使用命名空间简化代码
using namespace optiling;

/**
 * @brief 算子原型定义
 * 
 * 定义算子的输入输出参数、属性、Shape 推导函数等
 */
static ge::graphStatus AddCustomProtoRegister(void)
{
    // 1. 定义算子输入输出参数
    gert::OpDef opDef;
    
    // 输入参数
    opDef.AddInput("x", ge::DT_FLOAT16, ge::FORMAT_ND)
          .AddInput("y", ge::DT_FLOAT16, ge::FORMAT_ND);
    
    // 输出参数
    opDef.AddOutput("z", ge::DT_FLOAT16, ge::FORMAT_ND);
    
    // 2. 设置 Shape 推导函数
    opDef.SetInferShapeFn(InferShape);
    opDef.SetInferDataTypeFn(InferDataType);
    
    // 3. 设置 Tiling 函数
    opDef.SetTilingFn(TilingFunc);
    
    // 4. 注册算子
    RETURN_IF_FAILED(opDef.RegisterOpDef());
    
    return ge::graphSuccess;
}

/**
 * @brief 算子编译时入口函数
 * 
 * 在算子编译阶段被调用，用于：
 * - 注册算子原型
 * - 执行 Shape 推导
 * - 执行 Tiling 计算
 */
extern "C" ge::graphStatus AddCustomCompile(void)
{
    // 注册算子原型
    RETURN_IF_FAILED(AddCustomProtoRegister());
    
    return ge::graphSuccess;
}
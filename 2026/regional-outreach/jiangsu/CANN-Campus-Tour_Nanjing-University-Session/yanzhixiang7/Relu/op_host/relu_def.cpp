/*!
 * \file relu_def.cpp
 * \brief Relu算子的定义
 *
 * 本文件定义了Relu算子的接口，包括输入输出规格、支持的数据类型、格式以及
 * AI Core编译配置。算子定义对于在CANN框架中注册和验证算子是必需的。
 *
 * 算子规格（按开发需求）：
 * - 算子名称：Relu
 * - 输入x / 输出y：1进1出，4维ND格式，float16
 * - 计算公式：y = max(x, 0)
 */
#include "register/op_def_registry.h"

namespace ops {
/*!
 * \brief Relu算子类定义
 *
 * 该类定义了执行逐元素ReLU激活的Relu算子，接收一个输入张量x，
 * 产生形状相同的输出张量y = max(x, 0)。
 *
 * 支持的数据类型: FLOAT16
 * 支持的格式: ND (n维格式)，4维
 */
class Relu : public OpDef {
public:
    /*!
     * \brief Relu算子的构造函数
     * \param name 算子实例的名称
     *
     * 定义算子接口，包括：
     * - 一个必需输入 (x)
     * - 一个必需输出 (y)
     * - 支持的数据类型和格式
     * - AI Core编译配置
     */
    explicit Relu(const char* name) : OpDef(name)
    {
        // 定义输入x的规格
        this->Input("x")                                        // 输入x名称定义
            .ParamType(REQUIRED)                                // 必选输入参数
            .DataType({ge::DT_FLOAT16})                         // 支持的数据类型：float16
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})             // 支持的格式：n维格式
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND}) // 未确定大小shape对应的format格式
            .AutoContiguous();                                  // 内存自动连续化
        // 定义输出y的规格
        this->Output("y")                                        // 输出y名称定义
            .ParamType(REQUIRED)                                 // 必选输出参数
            .DataType({ge::DT_FLOAT16})                          // 支持的数据类型：float16
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})              // 支持的格式：n维格式
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})  // 未确定大小shape对应的format格式
            .AutoContiguous();                                   // 内存自动连续化

        // AI Core编译配置
        OpAICoreConfig aicoreConfig;
        aicoreConfig
            .DynamicCompileStaticFlag(true)                // 启用静态动态编译标志
            .DynamicFormatFlag(false)                      // 禁用动态格式标志（仅支持ND）
            .DynamicRankSupportFlag(true)                  // 启用动态rank支持
            .DynamicShapeSupportFlag(true)                 // 启用动态shape支持
            .NeedCheckSupportFlag(false)                   // 禁用检查支持标志
            .PrecisionReduceFlag(true)                     // 启用精度降低标志
            .ExtendCfgInfo("opFile.value", "relu");        // 指定kernel入口文件名

        // 添加目标芯片的AI Core配置
        // 说明：默认配置ascend910b（对应op_host/config/ascend910b/下的配置文件）；
        // 如需支持其他芯片（如Ascend310P/ascend910_93/ascend950），
        // 追加对应的AddConfig，并按需补充op_host/config/<soc>/目录。
        this->AICore().AddConfig("ascend910b", aicoreConfig);
    }
};
OP_ADD(Relu); // 注册算子到算子信息库
} // namespace ops

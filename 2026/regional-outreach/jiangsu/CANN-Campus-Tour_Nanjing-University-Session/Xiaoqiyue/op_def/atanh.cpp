/**
 * @file atanh.cpp
 * @brief Atanh算子定义文件 (original op def)
 *
 * 规格:
 *   输入 x: 4维 [N4, N3, N2, N1], float16, ND
 *   输出 y: 4维 [N4, N3, N2, N1], float16, ND
 */
#include "op_def/common.h"
#include "op_def/op_def.h"
#include "op_def/param.h"
#include "op_def/register.h"

class AtanhOpDef : public OpDef {
public:
    AtanhOpDef()
    {
        this->Name("Atanh")
            ->Input("x", TensorDesc(TensorList(TensorFloat16), 4, TensorFormat::ND))
            ->Output("y", TensorDesc(TensorList(TensorFloat16), 4, TensorFormat::ND))
            ->KernelName("atanh");
    }
};

REGISTER_OP(AtanhOpDef);

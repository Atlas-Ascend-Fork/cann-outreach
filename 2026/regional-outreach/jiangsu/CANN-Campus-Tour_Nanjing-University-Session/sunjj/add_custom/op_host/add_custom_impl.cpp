#include "acl/acl.h"
#include "ascendc.h"
#include "register/op_impl.h"
#include <cstring>

using namespace AscendC;

// 算子注册结构体
struct add_custom_info {
    static const char* name;
    static const char* inputType;
    static const char* outputType;
    static const char* format;
    static TILING_FUNC(tiling_fn);
};

const char* add_custom_info::name = "add_custom";
const char* add_custom_info::inputType = "float16";
const char* add_custom_info::outputType = "float16";
const char* add_custom_info::format = "ND";

// Host 侧算子实现函数
// 负责准备输入数据、调用 kernel、返回结果
aclError add_custom_run(aclOpRunContext runContext) {
    // 获取输入输出张量信息
    aclOpInput* inputs = runContext->inputs;
    aclOpOutput* outputs = runContext->outputs;
    
    // 获取输入张量数据地址
    GM_ADDR xGM = (GM_ADDR)inputs[0]->data;
    GM_ADDR yGM = (GM_ADDR)inputs[1]->data;
    
    // 获取输出张量数据地址
    GM_ADDR zGM = (GM_ADDR)outputs[0]->data;
    
    // 获取张量形状信息
    const int64_t* xShape = inputs[0]->shape;
    int32_t xN2 = (int32_t)xShape[0];
    int32_t xN1 = (int32_t)xShape[1];
    
    // 计算总元素数
    int32_t totalLen = xN2 * xN1;
    
    // 分配设备内存（如果需要在 Host 侧分配）
    aclrtStream stream = runContext->stream;
    
    // 调用 Kernel 执行加法
    // 注意：实际 Ascend C 中通过 kernel launch 机制调用
    // 这里简化为直接调用（实际应根据框架要求调整）
    add_custom_kernel<float16>(xGM, yGM, zGM, totalLen);
    
    return ACL_SUCCESS;
}

// 注册算子
REGISTER_OP(add_custom, add_custom_run)
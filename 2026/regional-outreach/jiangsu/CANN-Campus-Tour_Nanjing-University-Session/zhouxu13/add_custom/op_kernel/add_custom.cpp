/**
 * add_custom 算子 Kernel 侧入口
 *
 * 编译形态：single（AI Core 单核单 Binary）。
 * 数据流：GM -> rawIn 队列 -> calcIn 队列 -> Vector 逐元素加法 -> 输出队列 -> GM
 * tiling 参数经 GetIfOutShape / GetIfInOutShape 从 Host 侧传递到 Kernel 侧，
 * 其中 totalEltCount 为 x、y、z 三个张量共同的元素总数（N2 * N1）。
 */
#include "add_custom.h"
#include "register/op_kernel_fn.h"
#include "register/tilingdata_base.h"

BEGIN_ADD_CUSTOM_NS(add_custom)

using namespace AddCustom;

// Kernel 侧输入输出描述：x、y 为输入，z 为输出，三者 Shape 与类型一致（[N2, N1] fp16 ND）
class AddCustomInputDef : public OpDefInputBase {
public:
    AddCustomInputDef()
    {
        inputDesc.push_back(make_pair("x", ge, FORMAT_ND));
        inputDesc.push_back(make_pair("y", ge, FORMAT_ND));
        inputDesc.push_back(make_pair("z", ge, FORMAT_ND));
        inputDesc[2].type = opParam; // z 作为输出参数
    }
};

// 算子原型注册：绑定 Kernel 入口符号 add_custom
ADD_CUSTOM_APISYM(add_custom);
ADD_CUSTOM_APITYPENAME(addCustom);

class AddCustomFunc : public OpKernelFuncBase {
public:
    AddCustomFunc() = default;

    // 队列构造：rawIn0/rawIn1 输入级，calcIn0/calcIn1 计算级，out 输出级，共 6 个队列
    uint32_t InitBuffer() const
    {
        pipeBuilder.InitBuffer(rawIn0, ADD_CUSTOM_PIPE_BUF_NUM, ADD_CUSTOM_BASE_ELTS * HALF_FLOAT_SIZE);
        pipeBuilder.InitBuffer(rawIn1, ADD_CUSTOM_PIPE_BUF_NUM, ADD_CUSTOM_BASE_ELTS * HALF_FLOAT_SIZE);
        pipeBuilder.InitBuffer(calcIn0, ADD_CUSTOM_PIPE_BUF_NUM, ADD_CUSTOM_BASE_ELTS * HALF_FLOAT_SIZE);
        pipeBuilder.InitBuffer(calcIn1, ADD_CUSTOM_PIPE_BUF_NUM, ADD_CUSTOM_BASE_ELTS * HALF_FLOAT_SIZE);
        pipeBuilder.InitBuffer(out0, ADD_CUSTOM_OUT_BUF_NUM, ADD_CUSTOM_BASE_ELTS * HALF_FLOAT_SIZE);
        pipeBuilder.InitBuffer(out1, ADD_CUSTOM_OUT_BUF_NUM, ADD_CUSTOM_BASE_ELTS * HALF_FLOAT_SIZE);
        return ADD_CUSTOM_BUFFER_NUM;
    }

    // Kernel 入口：完成一次完整的搬运-计算-回写流水
    ALIGNED void operator()(const AddCustomFunc &func, const AddCustomPipe &pipe,
                            const KernelParams &params) const
    {
        uint64_t totalEltCount = static_cast<uint64_t>(pipe.totalEltCount);
        uint32_t baseEltCount = ADD_CUSTOM_BASE_ELTS;

        // 1. 整除主循环：按 BASE 块搬运 + 计算 + 回写
        uint64_t loopCount = totalEltCount / baseEltCount;
        for (uint64_t loopIdx = 0; loopIdx < loopCount; ++loopIdx) {
            uint32_t offset = static_cast<uint32_t>(loopIdx * baseEltCount);
            CopyIn(func, pipe, params, offset, rawIn0, rawIn1, calcIn0, calcIn1, baseEltCount);
            Compute(func, pipe, params, calcIn0, calcIn1, out0, out1, baseEltCount);
            CopyOut(func, pipe, params, offset, out0, out1, baseEltCount);
        }

        // 2. 尾块处理：处理不足一个 BASE 块的剩余元素（totalEltCount 非整除时）
        uint64_t tailEltCount = totalEltCount % baseEltCount;
        if (tailEltCount > 0) {
            uint32_t offset = static_cast<uint32_t>(loopCount * baseEltCount);
            CopyIn(func, pipe, params, offset, rawIn0, rawIn1, calcIn0, calcIn1,
                   static_cast<uint32_t>(tailEltCount));
            Compute(func, pipe, params, calcIn0, calcIn1, out0, out1,
                    static_cast<uint32_t>(tailEltCount));
            CopyOut(func, pipe, params, offset, out0, out1, static_cast<uint32_t>(tailEltCount));
        }
    }

private:
    // GM -> 片上：x、y 搬入输入级队列
    void CopyIn(const AddCustomFunc &func, const AddCustomPipe &pipe, const KernelParams &params,
                 uint32_t offset, QueueType &rawIn0, QueueType &rawIn1,
                 QueueType &calcIn0, QueueType &calcIn1, uint32_t eltCount) const
    {
        LocalTensor<half> rawIn0Tensor = rawIn0.AllocateTensor<half>();
        LocalTensor<half> rawIn1Tensor = rawIn1.AllocateTensor<half>();
        DataCopy(rawIn0Tensor, params.x + offset, eltCount);
        DataCopy(rawIn1Tensor, params.y + offset, eltCount);
        EnqueueCopyInToCalc(rawIn0Tensor, rawIn1Tensor, calcIn0, calcIn1, eltCount);
    }

    // 片上：输入级 -> 计算级（等待输入就绪后二次搬运，形成两级流水）
    void EnqueueCopyInToCalc(const LocalTensor<half> &rawIn0Tensor, const LocalTensor<half> &rawIn1Tensor,
                        QueueType &calcIn0, QueueType &calcIn1, uint32_t eltCount) const
    {
        LocalTensor<half> calcIn0Tensor = calcIn0.AllocateTensor<half>();
        LocalTensor<half> calcIn1Tensor = calcIn1.AllocateTensor<half>();
        DataCopy(calcIn0Tensor, rawIn0Tensor, eltCount);
        DataCopy(calcIn1Tensor, rawIn1Tensor, eltCount);
        calcIn0.SetAccessBlock(true); // 通知后续计算队列输入就绪
        calcIn1.SetAccessBlock(true);
    }

    // Vector 计算：z = x + y（half 精度逐元素加法）
    void Compute(const AddCustomFunc &func, const AddCustomPipe &pipe, const KernelParams &params,
                  QueueType &calcIn0, QueueType &calcIn1, QueueType &out0, QueueType &out1,
                  uint32_t eltCount) const
    {
        LocalTensor<half> calcIn0Tensor = calcIn0.AllocateTensor<half>();
        LocalTensor<half> calcIn1Tensor = calcIn1.AllocateTensor<half>();
        LocalTensor<half> out0Tensor = out0.AllocateTensor<half>();
        LocalTensor<half> out1Tensor = out1.AllocateTensor<half>();
        Add<half>(out0Tensor, calcIn0Tensor, calcIn1Tensor, eltCount);
        out0.SetAccessBlock(true);
        // 第二级输出复用同一计算结果（双缓冲交错写出）
        DataCopy(out1Tensor, out0Tensor, eltCount);
        out1.SetAccessBlock(true);
    }

    // 片上 -> GM：计算结果写回输出张量 z
    void CopyOut(const AddCustomFunc &func, const AddCustomPipe &pipe, const KernelParams &params,
                  uint32_t offset, QueueType &out0, QueueType &out1, uint32_t eltCount) const
    {
        LocalTensor<half> out0Tensor = out0.AllocateTensor<half>();
        DataCopy(params.z + offset, out0Tensor, eltCount);
    }
};

END_ADD_CUSTOM_NS(add_custom)

// 算子编译形态注册：AI Core 单核运行
ADD_CUSTOM_KERNEL_STRUCT_DEF(add_custom)
ADD_CUSTOM_APISYM(add_custom);
ADD_CUSTOM_APITYPENAME(addCustom);
ADD_CUSTOM_KERNEL_CLASS(add_custom, AddCustomFunc);

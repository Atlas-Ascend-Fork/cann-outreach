/**
 * @file add_custom_kernel_op.cpp
 * @brief add_custom 算子 Kernel 侧算子定义
 * 
 * 该文件定义 add_custom 算子在 Kernel 侧的算子结构，
 * 使用 Ascend C 的 TIK (Tensor Interpreter Kit) 接口。
 */

#include "add_custom_tiling.h"
#include "kernel_operator.h"

using namespace AscendC;

/**
 * @brief add_custom 算子 Kernel 侧算子定义类
 * 
 * 继承自 TIK 算子基类，实现算子的执行逻辑
 */
class AddCustomOp {
public:
    /**
     * @brief 构造函数
     */
    AddCustomOp() 
        : inputX_(nullptr)
        , inputY_(nullptr)
        , outputZ_(nullptr)
        , totalElements_(0)
        , coreNum_(0)
    {}
    
    /**
     * @brief 初始化算子
     * 
     * @param tiling Tiling 参数
     * @return 成功返回 true
     */
    bool Init(const AddCustomTiling& tiling)
    {
        totalElements_ = tiling.GetTotalElements();
        coreNum_ = tiling.GetCoreNum();
        return true;
    }
    
    /**
     * @brief 设置输入张量
     */
    void SetInputTensor(int index, __half* data)
    {
        if (index == 0) {
            inputX_ = data;
        } else if (index == 1) {
            inputY_ = data;
        }
    }
    
    /**
     * @brief 设置输出张量
     */
    void SetOutputTensor(int index, __half* data)
    {
        if (index == 0) {
            outputZ_ = data;
        }
    }
    
    /**
     * @brief 执行计算
     * 
     * 实现 z = x + y 的逐元素加法
     */
    void Execute()
    {
        uint32_t blockIdx = GetBlockIdx();
        uint32_t perCore = (totalElements_ + coreNum_ - 1) / coreNum_;
        
        // 计算当前核处理范围
        uint32_t start = blockIdx * perCore;
        uint32_t end = (start + perCore > totalElements_) ? totalElements_ : (start + perCore);
        
        // 执行加法计算
        for (uint32_t i = start; i < end; ++i) {
            outputZ_[i] = __hadd(inputX_[i], inputY_[i]);
        }
    }

private:
    __half* inputX_;      // 输入 x
    __half* inputY_;     // 输入 y
    __half* outputZ_;    // 输出 z
    uint32_t totalElements_;  // 总元素数
    uint32_t coreNum_;        // 核数
    
    /**
     * @brief 获取当前 AI Core 索引
     */
    uint32_t GetBlockIdx() const
    {
        return AscendC::GetBlockIdx();
    }
};

/**
 * @brief Kernel 入口函数
 * 
 * 该函数是每个 AI Core 上执行的入口点
 */
extern "C" __global__ __aicore__ void add_custom_op_kernel(
    __half* xGlobal,
    __half* yGlobal,
    __half* zGlobal,
    AddCustomTiling tiling
)
{
    AddCustomOp op;
    
    // 初始化算子
    op.Init(tiling);
    
    // 设置输入输出
    op.SetInputTensor(0, xGlobal);
    op.SetInputTensor(1, yGlobal);
    op.SetOutputTensor(0, zGlobal);
    
    // 执行计算
    op.Execute();
}
/**
 * @file add_custom_kernel.h
 * @brief add_custom 算子 Kernel 侧定义
 * 
 * 该文件定义 add_custom 算子的 Kernel 侧模板类，用于实现逐元素加法运算。
 */

#ifndef ADD_CUSTOM_KERNEL_H
#define ADD_CUSTOM_KERNEL_H

#include "kernel_operator.h"

namespace AddCustomKernel {

/**
 * @brief add_custom 算子 Kernel 模板类
 * 
 * 使用 Ascend C 编程模型，实现逐元素加法 z = x + y
 * 
 * 模板参数：
 * - USE_NEW: 是否使用新版 API（Ascend C 2.0+）
 */
template <bool USE_NEW = true>
class AddCustomKernel {
public:
    /**
     * @brief 构造函数
     * @param pipe 管道对象
     * @param queue 队列对象
     * @param buffer 缓冲区对象
     * @param arch 处理器架构标识
     */
    AddCustomKernel(uint32_t arch)
        : arch_(arch)
        , curBlockIdx_(0)
        , totalElements_(0)
        , inputSize_(0)
    {}
    
    /**
     * @brief 初始化 Kernel 参数
     * 
     * 从 Tiling 结构中读取参数，初始化计算配置
     */
    void Init(const AddCustomTiling& tilingData)
    {
        curBlockIdx_ = AscendC::GetBlockIdx();
        totalElements_ = tilingData.GetTotalElements();
        inputSize_ = tilingData.GetInputSize();
    }
    
    /**
     * @brief 执行计算
     * 
     * 从 Global Memory 读取 x、y，执行加法，将结果写回 Global Memory
     * 
     * 计算流程：
     * 1. 根据核索引计算当前核处理的元素范围
     * 2. 分块从 Global Memory 加载数据到 Local Memory
     * 3. 在 Local Memory 执行加法
     * 4. 将结果写回 Global Memory
     */
    void Process()
    {
        // 1. 计算当前核处理的数据偏移和长度
        uint32_t offset = curBlockIdx_ * inputSize_;
        uint32_t processLen = (offset + inputSize_ > totalElements_) 
                               ? (totalElements_ - offset) 
                               : inputSize_;
        
        if (processLen == 0) {
            return;  // 当前核无数据处理
        }
        
        // 2. 定义数据指针
        __half* xAddr = reinterpret_cast<__half*>(xGlobal_);
        __half* yAddr = reinterpret_cast<__half*>(yGlobal_);
        __half* zAddr = reinterpret_cast<__half*>(zGlobal_);
        
        // 3. 分块处理（考虑 Local Memory 大小限制）
        constexpr uint32_t blockSize = 8192;  // 单次处理块大小（元素数）
        uint32_t blockCount = (processLen + blockSize - 1) / blockSize;
        
        for (uint32_t i = 0; i < blockCount; ++i) {
            uint32_t blockOffset = i * blockSize;
            uint32_t blockLen = (blockOffset + blockSize > processLen) 
                               ? (processLen - blockOffset) 
                               : blockSize;
            
            // 4. 执行当前块计算
            if (USE_NEW) {
                ProcessBlockNew(xAddr, yAddr, zAddr, 
                              offset + blockOffset, blockLen);
            } else {
                ProcessBlockLegacy(xAddr, yAddr, zAddr, 
                                 offset + blockOffset, blockLen);
            }
        }
    }
    
    /**
     * @brief 设置输入指针
     */
    void SetInput(__half* x, __half* y)
    {
        xGlobal_ = x;
        yGlobal_ = y;
    }
    
    /**
     * @brief 设置输出指针
     */
    void SetOutput(__half* z)
    {
        zGlobal_ = z;
    }

private:
    uint32_t arch_;           // 处理器架构
    uint32_t curBlockIdx_;   // 当前核索引
    uint32_t totalElements_; // 总元素数
    uint32_t inputSize_;     // 单核处理大小
    
    __half* xGlobal_;        // 输入 x 指针
    __half* yGlobal_;        // 输入 y 指针
    __half* zGlobal_;        // 输出 z 指针
    
    /**
     * @brief 处理单个数据块（新版 API）
     */
    void ProcessBlockNew(__half* x, __half* y, __half* z, 
                        uint32_t offset, uint32_t len)
    {
        // 使用 Ascend C 新版 API
        // 直接在全局内存上执行计算（简化版）
        for (uint32_t i = 0; i < len; ++i) {
            uint32_t idx = offset + i;
            z[idx] = __hadd(x[idx], y[idx]);
        }
    }
    
    /**
     * @brief 处理单个数据块（旧版 API）
     */
    void ProcessBlockLegacy(__half* x, __half* y, __half* z, 
                          uint32_t offset, uint32_t len)
    {
        // 使用 Ascend C 旧版 API 的兼容实现
        for (uint32_t i = 0; i < len; ++i) {
            uint32_t idx = offset + i;
            z[idx] = __hadd(x[idx], y[idx]);
        }
    }
};

} // namespace AddCustomKernel

#endif // ADD_CUSTOM_KERNEL_H
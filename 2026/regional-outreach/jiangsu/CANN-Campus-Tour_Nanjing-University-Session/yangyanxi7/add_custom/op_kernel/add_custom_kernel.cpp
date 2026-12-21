/**
 * AddCustom 算子 Kernel 侧实现
 * 功能: z = x + y (逐元素加法)
 * Shape: [N2, N1], 数据类型: float16, 格式: ND
 */

#include "kernel_operator.h"

using namespace AscendC;

template <typename T>
class KernelAddCustom {
public:
    __init__(void) {}

    template <typename T>
    __aicore__ inline KernelAddCustom() {}

    template <typename T>
    __aicore__ inline void Init(GM_addr_t xAddr, GM_addr_t yAddr, GM_addr_t zAddr, uint32_t totalNum,
                                uint32_t coreNum, uint32_t singleCoreLoop, uint32_t eachIter)
    {
        // 计算当前核的处理范围
        uint32_t coreId = GetBlockIdx();
        uint32_t coreStart = coreId * singleCoreLoop * eachIter;

        // 设置输入输出 GM 地址
        x.SetGlobalBuffer((__gm__ T*)(xAddr + coreStart * sizeof(T));
        y.SetGlobalBuffer((__gm__ T*)(yAddr + coreStart * sizeof(T));
        z.SetGlobalBuffer((__gm__ T*)(zAddr + coreStart * sizeof(T));

        // 设置处理参数
        this->totalNum = totalNum;
        this->coreNum = coreNum;
        this->singleCoreLoop = singleCoreLoop;
        this->eachIter = eachIter;
        this->coreStart = coreStart;
        this->coreEnd = coreStart + singleCoreLoop * eachIter;

        // 初始化队列
        pipeConfigQueue();
    }

    template <typename T>
    __aicore__ inline void Process()
    {
        // 计算实际需要处理的元素数
        uint32_t processNum = coreEnd - coreStart;
        if (processNum > totalNum - coreStart) {
            processNum = totalNum - coreStart;
        }
        if (processNum <= 0) {
            return;
        }

        // 循环处理
        for (uint32_t i = 0; i < singleCoreLoop; i++) {
            uint32_t offset = i * eachIter;
            uint32_t remain = processNum - offset;
            uint32_t iter = (remain < eachIter) ? remain : eachIter;

            if (iter > 0) {
                AddCustomLoop<T>(x[offset], y[offset], z[offset], iter);
            }
        }
    }

private:
    template <typename T>
    __aicore__ inline void AddCustomLoop(const __gm__ T& x, const __gm__ T& y, __gm__ T& z, uint32_t iter)
    {
        // 逐元素加法
        for (uint32_t i = 0; i < iter; i++) {
            z[i] = x[i] + y[i];
        }
    }

    __aicore__ inline void pipeConfigQueue() {}

private:
    TPipeBuffer<T, PIPE_BUF_NUM> buf;
    TPipe pipe;

    uint32_t totalNum;
    uint32_t coreNum;
    uint32_t singleCoreLoop;
    uint32_t eachIter;
    uint32_t coreStart;
    uint32_t coreEnd;

    GlobalTensor<T> x;
    GlobalTensor<T> y;
    GlobalTensor<T> z;
};

extern "C" __global__ __aicore__ void add_custom(__gm__ half* x, __gm__ half* y, __gm__ half* z,
                                                  __gm__ uint8_t* tilingData)
{
    // 解析 tiling 数据
    AddCustomTilingData* tiling = (__AddCustomTilingData*)tilingData;
    uint32_t totalNum = tiling->totalNum;
    uint32_t coreNum = tiling->coreNum;
    uint32_t singleCoreLoop = tiling->singleCoreLoop;
    uint32_t eachIter = tiling->eachIter;

    // 实例化核函数
    KernelAddCustom<half> op;
    op.Init(x, y, z, totalNum, coreNum, singleCoreLoop, eachIter);
    op.Process();
}
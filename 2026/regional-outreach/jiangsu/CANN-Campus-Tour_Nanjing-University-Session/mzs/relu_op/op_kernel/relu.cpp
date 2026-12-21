/**
 * relu Kernel 实现
 * 对输入张量 x 执行 ReLU 激活函数计算，返回结果张量 z
 * 数学公式: z = relu(x) = max(0, x)
 * Shape: [N4, N3, N2, N1] (4维)
 * 数据类型: float16
 * 数据格式: ND
 * 
 * ReLU 函数定义:
 *   relu(x) = x  当 x > 0
 *   relu(x) = 0  当 x <= 0
 */

#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;

class KernelRelu {
public:
    __init__ void Init(const ReluTiling& tiling);
    __kernel__ void operator()();

private:
    uint64_t calcEltsPerCore;
    uint64_t tailEltsPerCore;
    uint64_t coreNum;
    uint64_t coreIdx;
    uint64_t calcEltsPerBlock;
    uint64_t tailEltsPerBlock;
    uint64_t blockNum;
    uint64_t blockIdx;

    int64_t repeatTimes;
    int64_t singleRepeatElementNum;
    int64_t tailElemNum;
    bool hasTail;
};

__init__ POWER void KernelRelu::Init(const ReluTiling& tiling)
{
    coreNum = tiling.coreNum;
    coreIdx = tiling.coreIdx;
    calcEltsPerCore = tiling.calcEltsPerCore;
    tailEltsPerCore = tiling.tailEltsPerCore;
    calcEltsPerBlock = tiling.calcEltsPerBlock;
    tailEltsPerBlock = tiling.tailEltsPerBlock;
    blockNum = tiling.blockNum;
    blockIdx = tiling.blockIdx;

    repeatTimes = tiling.repeatTimes;
    singleRepeatElementNum = tiling.singleRepeatElementNum;
    tailElemNum = tiling.tailElemNum;
    hasTail = tiling.hasTail;
}

__kernel__ void KernelRelu::operator()()
{
    // 定义临时变量
    TBuf inputBuf;
    TBuf outputBuf;

    // 计算当前核需要处理的数据范围
    uint64_t currentCoreCalcStart = coreIdx * calcEltsPerCore;
    uint64_t currentCoreCalcEnd = currentCoreCalcStart + calcEltsPerCore;
    uint64_t currentCoreTotalEnd = currentCoreCalcEnd + tailEltsPerCore;

    // 初始化管道
    pipe.InitBuffer(inputBuf, calcEltsPerCore * sizeof(half) * BUFFER_NUM);
    pipe.InitBuffer(outputBuf, calcEltsPerCore * sizeof(half) * BUFFER_NUM);

    // 获取输入输出指针
    half* inputPtr = inputBuf.Get<half>();
    half* outputPtr = outputBuf.Get<half>();

    // 处理主体数据（按 repeat 分块处理）
    for (int64_t i = 0; i < repeatTimes; i++) {
        uint64_t offset = currentCoreCalcStart + i * singleRepeatElementNum;

        // 搬运输入数据到 UB
        DataCopy(inputBuf, offset, singleRepeatElementNum);

        // 执行 ReLU 计算
        // relu(x) = max(0, x)
        // 使用 Ascend C 提供的 Relu API
        Relu(outputBuf, inputBuf, singleRepeatElementNum);

        // 搬运输出数据到 GM
        DataCopy(offset, outputBuf, singleRepeatElementNum);
    }

    // 处理尾部数据
    if (hasTail && tailElemNum > 0) {
        uint64_t tailOffset = currentCoreCalcEnd;
        DataCopy(inputBuf, tailOffset, tailElemNum);
        Relu(outputBuf, inputBuf, tailElemNum);
        DataCopy(tailOffset, outputBuf, tailElemNum);
    }
}

extern "C" __global__ __aicore__ void relu(GM_ADDR x, GM_ADDR z, GM_ADDR tiling)
{
    // 解析 tiling 参数
    ReluTiling tilingData;
    GetTiling(tiling, tilingData);

    // 初始化 kernel 对象
    KernelRelu op;
    op.Init(tilingData);

    // 执行计算
    op(x, z);
}
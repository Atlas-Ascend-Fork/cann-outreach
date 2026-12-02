/**
 * @file    add_custom.cpp
 * @brief   add_custom 算子 设备侧（AI Core）kernel 实现
 *
 * 算子功能：z = x + y（逐元素加法）
 *  - 输入 x、y 与输出 z 均为 2 维张量 [N2, N1]，float16 (half)，ND 格式
 *  - 将 [N2, N1] 展平为一维序列（逐元素加法与排布无关），按核心分块，
 *    逐块完成 CopyIn -> Add -> CopyOut
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

/**
 * @brief add_custom kernel 主体
 */
__aicore__ void AddCustomKernel()
{
    // 1. 初始化管路与队列
    TPipe pipe;
    TQue<QuePosition::VECTOR_IN0, 1> xPipe;   // x 数据队列（GM -> UB）
    TQue<QuePosition::VECTOR_IN1, 1> yPipe;   // y 数据队列（GM -> UB）
    TQue<QuePosition::CALC_OUT, 1> tmpPipe;   // 加法中间结果队列（UB）
    TQue<QuePosition::VECTOR_OUT, 1> zPipe;   // z 输出队列（UB -> GM）
    pipe.InitBuffer(xPipe, 1);
    pipe.InitBuffer(yPipe, 1);
    pipe.InitBuffer(tmpPipe, 1);
    pipe.InitBuffer(zPipe, 1);

    // 2. 获取全局张量：x(输入0)、y(输入1)、z(输出0)
    auto x = GetTensor<half>();
    auto y = GetTensor<half>(1);
    auto z = GetTensor<half>(2);

    // 3. 获取 tiling 数据
    TilingData_t gMParam;
    GetTilingParam(&gMParam);
    auto &tiling = reinterpret_cast<AddCustomTilingData &>(gMParam.tiling);

    // 4. 当前核心 id；超出分块数的核心无数据，直接返回
    const uint32_t coreId = GetBlockIdx();
    if (coreId >= static_cast<uint32_t>(tiling.blockNum)) {
        return;
    }
    const uint32_t coreOffset = tiling.dataOffset[coreId];  // 本块起始元素偏移
    const uint32_t coreLen = tiling.dataLen[coreId];        // 本块元素个数

    // 5. 分配 UB 缓冲
    auto xUB = xPipe.AllocTensor<TPosition::UB, half>();
    auto yUB = yPipe.AllocTensor<TPosition::UB, half>();
    auto tmpUB = tmpPipe.AllocTensor<TPosition::UB, half>();
    auto zUB = zPipe.AllocTensor<TPosition::UB, half>();

    TCopyIn copyIn;
    TCopyOut copyOut;

    // 6. 按 ADD_CUSTOM_VECTOR_MAX 分块：CopyIn -> Add -> CopyOut
    for (uint32_t i = 0; i < coreLen; i += ADD_CUSTOM_VECTOR_MAX) {
        const uint32_t curLen =
            (coreLen - i > ADD_CUSTOM_VECTOR_MAX) ? ADD_CUSTOM_VECTOR_MAX : (coreLen - i);

        auto xBlock = x.Slice(coreOffset + i, coreOffset + i + curLen);
        auto yBlock = y.Slice(coreOffset + i, coreOffset + i + curLen);
        auto zBlock = z.Slice(coreOffset + i, coreOffset + i + curLen);

        copyIn(xUB, xBlock, curLen);
        copyIn(yUB, yBlock, curLen);
        Add(tmpUB, xUB, yUB, curLen);   // z = x + y
        copyOut(zUB, tmpUB, curLen);
        copyOut(zBlock, zUB, curLen);
    }
}

/**
 * @brief 算子入口（由框架调用）
 */
extern "C" __global__ void add_custom()
{
    AddCustomKernel();
}

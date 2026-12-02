/**
 * @file add_custom.cpp
 * @brief AddCustom 算子 Kernel 侧实现（逐元素加法：z = x + y）
 *
 * 数据流：GM -> (MTE2 搬运) -> UB -> (Vector 计算 Add) -> UB -> (MTE3 搬运) -> GM
 * 多核调度：Host 侧通过 BlockDim 指定核数，Kernel 侧按核把总数据量连续切分，
 *           每个核处理自己的区段，最后一个核处理剩余数据，避免遗漏与重复。
 */
#include "kernel_operator.h"
#include "../op_host/add_custom_tiling.h"

namespace {
// 每个分块处理的数据量：8192 个 float16 元素 = 16KB，落在 UB 单缓冲安全范围内
constexpr uint32_t BLOCK_ELEMS = 8192;
}  // namespace

extern "C" __global__ __aicore__ void add_custom(
    __gm__ void *x, __gm__ void *y, __gm__ void *z, __gm__ void *workspace, __gm__ void *tiling)
{
    AscendC::InitSocState();

    // 注册并反序列化 Tiling 数据结构
    REGISTER_TILING_DEFAULT(optiling::AddCustomTiling);
    GET_TILING_DATA(tilingData, tiling);

    const uint32_t totalElems = tilingData.totalLength;
    const uint32_t blockNum = AscendC::GetBlockNum();   // AI Core 总数
    const uint32_t blockIdx = AscendC::GetBlockIdx();   // 当前核索引

    // 计算本核负责的元素区段：连续切分，最后一个核取余数
    const uint32_t perCore = totalElems / blockNum;
    const uint32_t start = perCore * blockIdx;
    const uint32_t count = (blockIdx == blockNum - 1) ? (totalElems - start) : perCore;

    // 本核输入 / 输出数据的 GM 地址（转换为 half_t 类型指针并偏移到本核区段）
    const __gm__ half_t *xIn = reinterpret_cast<const __gm__ half_t *>(x) + start;
    const __gm__ half_t *yIn = reinterpret_cast<const __gm__ half_t *>(y) + start;
    __gm__ half_t *zOut = reinterpret_cast<__gm__ half_t *>(z) + start;

    // Pipe 与队列：x / y 为输入（MTE2），z 为输出（MTE3）
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::QUE_INPUT, 1> xQueue;
    AscendC::TQue<AscendC::QuePosition::QUE_INPUT, 1> yQueue;
    AscendC::TQue<AscendC::QuePosition::QUE_OUTPUT, 1> zQueue;
    xQueue.InitBuffer<AscendC::PIPE_MTE2>(pipe, BLOCK_ELEMS);
    yQueue.InitBuffer<AscendC::PIPE_MTE2>(pipe, BLOCK_ELEMS);
    zQueue.InitBuffer<AscendC::PIPE_MTE3>(pipe, BLOCK_ELEMS);

    // 按分块循环处理本核区段
    for (uint32_t offset = 0; offset < count; offset += BLOCK_ELEMS) {
        const uint32_t curElems = (count - offset < BLOCK_ELEMS) ? (count - offset) : BLOCK_ELEMS;

        auto xT = xQueue.AllocTensor<half_t>();
        auto yT = yQueue.AllocTensor<half_t>();
        auto zT = zQueue.AllocTensor<half_t>();

        // GM -> UB：搬运本块 x、y
        AscendC::DataCopy(xT, xIn + offset, curElems);
        AscendC::DataCopy(yT, yIn + offset, curElems);

        // Vector 计算：z = x + y
        AscendC::Add(zT, xT, yT, curElems);

        // UB -> GM：写出本块 z
        AscendC::DataCopy(zOut + offset, zT, curElems);

        xQueue.FreeTensor(xT);
        yQueue.FreeTensor(yT);
        zQueue.FreeTensor(zT);
    }
}

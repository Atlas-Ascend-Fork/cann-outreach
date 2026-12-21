/**
 * add_custom_kernel.cpp
 * add_custom 算子 Kernel 侧实现（Ascend C）。
 *
 * 数学公式：z = x + y
 * 输入/输出均为 2 维张量 [N2, N1]，float16，ND 格式。
 *
 * 处理流程（单核视角）：
 *   1. 根据 Tiling 参数计算本核负责的偏移与数据量。
 *   2. 循环将 x、y 从 GM 搬运到 UB（Unified Buffer），
 *   3. 在 UB 上执行 FP16 逐元素加法。
 *   4. 将结果 z 从 UB 搬回 GM。
 */
#include "add_custom_kernel.h"
#include "add_custom_tiling.h"
#include "kernel_operator.h"
#include "data_copy.h"
#include "vector_ops.h"

namespace AscendC {
namespace op {

// 单核单次处理的 UB 缓冲元素数（与 host 侧 blockSize 一致，上限 32K）。
constexpr uint32_t ADD_CUSTOM_UB_BUFFER_SIZE = 32768;

template <typename T>
__aicore__ inline AddCustomKernel::AddCustomKernel() = default;

template <typename T>
__aicore__ inline void AddCustomKernel::Init(GM_ADDR GMX, GM_ADDR GMY, GM_ADDR GMZ,
                                        uint32_t totalElems, uint32_t blockSize, uint32_t coreNum) {
    // 1. 计算本核负责的起始偏移与元素数。
    uint32_t coreIdx = GetBlockIdx();
    uint32_t offset = coreIdx * blockSize;
    uint32_t elems = (totalElems - offset > blockSize) ? blockSize : (totalElems - offset);

    // 2. 初始化 GlobalTensor 与 LocalTensor（UB 缓冲）。
    xGm.SetGlobalBuffer((__half *)GMX + offset, elems);
    yGm.SetGlobalBuffer((__half *)GMY + offset, elems);
    zGm.SetGlobalBuffer((__half *)GMZ + offset, elems);

    // 3. 为 UB 缓冲分配空间（double buffer 以隐藏搬移延迟）。
    xLocal = queue.UnaryBufferMalloc<__half>(bufferSize * sizeof(__half));
    yLocal = queue.UnaryBufferMalloc<__half>(bufferSize * sizeof(__half));
    zLocal = queue.UnaryBufferMalloc<__half>(bufferSize * sizeof(__half));
}

template <typename T>
__aicore__ inline void AddCustomKernel::Process() {
    uint32_t coreIdx = GetBlockIdx();
    uint32_t offset = coreIdx * blockSize;
    uint32_t totalProcessed = 0;

    // 循环处理：每次最多处理 blockSize 个元素。
    while (totalProcessed < elems) {
        uint32_t curElems = (elems - totalProcessed > blockSize) ? blockSize : (elems - totalProcessed);
        uint32_t copyOffset = totalProcessed;

        // 1. 从 GM 搬运 x、y 到 UB（FP16，half 类型）。
        DataCopy(xLocal, xGm[copyOffset], curElems);
        DataCopy(yLocal, yGm[copyOffset], curElems);

        // 2. 在 UB 上执行 FP16 逐元素加法：z = x + y。
        //    使用 Ascend C 提供的向量加法指令。
        Add(zLocal, xLocal, yLocal, curElems);

        // 3. 将结果 z 从 UB 搬回 GM。
        DataCopy(zGm[copyOffset], zLocal, curElems);

        // 4. 同步：确保搬移完成后才进入下一轮。
        pipeBarrier.clearFlag(pipevec);
        totalProcessed += curElems;
    }
}

} // namespace op

// Kernel 注册宏（供 Kernel 框架调用）。
REG_KERNEL(AddCustom, AddCustomKernel<half>);

} // namespace AscendC
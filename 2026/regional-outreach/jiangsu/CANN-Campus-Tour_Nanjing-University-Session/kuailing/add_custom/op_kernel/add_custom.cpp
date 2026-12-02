/**
 * @file add_custom.cpp
 * @brief add_custom 算子 kernel（昇腾 C）
 *
 * 功能: z = x + y，逐元素加法
 * 输入: x, y —— 2 维 ND 张量 [N2, N1]，float16
 * 输出: z     —— 2 维 ND 张量 [N2, N1]，float16
 *
 * 说明: 逐元素运算与维度布局无关，按 ND 连续内存将 [N2, N1] 视为
 *       N2*N1 个 fp16 元素的一维序列处理；shape/dtype 约束的
 *       校验在 host 侧 Tiling 中完成（见 op_host/add_custom_tiling.cpp）。
 *
 * 平台: Ascend 910 系列 (CONFIG_PLATFORM=ascend910b)；
 *       310 系列请将 CONFIG_PLATFORM 改为 ascend310p。
 */

#include "kernel_operator.h"

#include "add_custom_tiling.h"

using namespace AscendC;

// UB 单块 buffer 的最大搬运字节数（由头文件按目标平台定义），
// 换算为 fp16 元素个数，作为每段搬运的批量大小
constexpr uint32_t COPY_REPEAT = MAX_COPYSIZE / sizeof(half);

/**
 * @brief 分段搬运 + 向量加法
 * @param x     输入张量 x 的 GM 地址
 * @param y     输入张量 y 的 GM 地址
 * @param z     输出张量 z 的 GM 地址
 * @param size  元素总数（N2 * N1，按 fp16 元素计）
 */
__aicore__ inline void BinaryAddKernel(const GM_ADDR x, const GM_ADDR y, GM_ADDR z, const uint32_t size)
{
    TPipe pipe;
    TBuf<AscendC::TPosition::VECCALC_A> xLocal;
    TBuf<AscendC::TPosition::VECCALC_B> yLocal;
    TBuf<AscendC::TPosition::VECCALC_C> zLocal;

    pipe.InitBuffer(xLocal, COPY_REPEAT);
    pipe.InitBuffer(yLocal, COPY_REPEAT);
    pipe.InitBuffer(zLocal, COPY_REPEAT);

    uint32_t remainSize = size;
    while (remainSize > 0) {
        const uint32_t copySize = remainSize < COPY_REPEAT ? remainSize : COPY_REPEAT;

        // M 块: 从 GM 搬运 x / y 到 UB
        pipe.DataCopyIn(x, xLocal, copySize);
        pipe.DataCopyIn(y, yLocal, copySize);

        // 同步: M -> V（输入数据就绪）
        pipe.SetFlag(AscendC::PipeFlag::M_V, BLOCK_M0);
        pipe.WaitFlag(AscendC::PipeFlag::M_V, BLOCK_M0);

        // V 块: 逐元素加法 z = x + y
        BinaryAdd(xLocal, yLocal, zLocal, copySize);

        // 同步: V -> M（计算完成，可搬运结果）
        pipe.SetFlag(AscendC::PipeFlag::V_M, BLOCK_M0);
        pipe.WaitFlag(AscendC::PipeFlag::V_M, BLOCK_M0);

        // M 块: 将 z 从 UB 搬回 GM
        pipe.DataCopyOut(zLocal, z, copySize);

        // 推进 GM 指针（GM_ADDR 为整型地址）
        x += copySize * sizeof(half);
        y += copySize * sizeof(half);
        z += copySize * sizeof(half);
        remainSize -= copySize;
    }

    // 收尾: 等待 M / V 块所有任务完成
    pipe.EndPipe(BLOCK_M0, BLOCK_V0);
}

/**
 * @brief 算子入口
 * @param x     输入张量 x
 * @param y     输入张量 y
 * @param z     输出张量 z
 * @param xSize GM 地址，指向 host 侧 Tiling 写入的元素总数（uint32_t）
 */
extern "C" __global__ __aicore__ void add_custom(const GM_ADDR x, const GM_ADDR y, GM_ADDR z, const GM_ADDR xSize)
{
    // 从 GM 读取元素总数（N2 * N1）
    uint32_t size = 0;
    AscendC::DataCopy(&size, xSize, sizeof(uint32_t));

    BinaryAddKernel(x, y, z, size);
}

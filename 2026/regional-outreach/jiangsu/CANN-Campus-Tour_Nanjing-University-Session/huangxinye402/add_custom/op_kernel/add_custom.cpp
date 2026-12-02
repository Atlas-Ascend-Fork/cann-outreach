/**
 * add_custom 算子 —— Ascend C Kernel 实现
 *
 * 算子规格：
 *   - 功能：z = x + y（逐元素加法）
 *   - Shape：2 维 [N2, N1]
 *   - 数据类型：float16
 *   - 数据格式：ND（行优先）
 *
 * 编程范式：TPipe/TQue 三级流水
 *   CopyIn（GM -> UB） -> Compute（Vector Add） -> CopyOut（UB -> GM）
 * 使用双缓冲（BUFFER_NUM = 2），使 DMA 搬运与矢量计算重叠执行。
 *
 * 并行策略：
 *   - 多核并行：Host 通过 SetSimdNumBlocks 决定核数，Kernel 内按
 *     GetBlockIdx() 计算本核数据偏移，最后一个核处理余数部分。
 *   - 单核切块：本核数据按 TILE_LENGTH（256 个元素 = 512B，32B 对齐）切块，
 *     尾部不足一块的部分单独搬运与计算。
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

namespace {
constexpr int32_t BUFFER_NUM = 2;      // 双缓冲，流水重叠
constexpr uint32_t TILE_LENGTH = 256;  // 每个 tile 的元素数（256 * sizeof(half) = 512B）
}

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}

    /**
     * 初始化：确定本核数据范围，设置 GM 起始地址，为 UB 队列分配 buffer
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const AddCustomTilingData *tiling, TPipe *pipeIn)
    {
        pipe = pipeIn;

        uint32_t blockIdx = GetBlockIdx();
        // 除最后一个核外，每个核处理 numPerCore 个元素；最后一个核处理含余数的部分
        total = (blockIdx < tiling->blockNum - 1) ? tiling->numPerCore : tiling->tailNumLastCore;

        // 本核数据按 TILE_LENGTH 切块
        tileNum = (total + TILE_LENGTH - 1) / TILE_LENGTH;
        tailCount = (tileNum > 0) ? (total - (tileNum - 1) * TILE_LENGTH) : 0;

        // 设置本核在 GM 上的起始地址（多核并行数据切分）与长度
        xGm.SetGlobalBuffer((__gm__ half *)x + blockIdx * tiling->numPerCore, total);
        yGm.SetGlobalBuffer((__gm__ half *)y + blockIdx * tiling->numPerCore, total);
        zGm.SetGlobalBuffer((__gm__ half *)z + blockIdx * tiling->numPerCore, total);

        // 为 UB 队列分配 buffer（单位：字节）
        pipe->InitBuffer(inQueueX, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe->InitBuffer(inQueueY, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe->InitBuffer(outQueueZ, BUFFER_NUM, TILE_LENGTH * sizeof(half));
    }

    /**
     * 核心处理：按 tile 循环执行 搬入 -> 计算 -> 搬出
     */
    __aicore__ inline void Process()
    {
        uint32_t offset = 0;
        for (uint32_t i = 0; i < tileNum; ++i) {
            uint32_t count = (i == tileNum - 1) ? tailCount : TILE_LENGTH;
            CopyIn(offset, count);
            Compute(count);
            CopyOut(offset, count);
            offset += count;
        }
    }

private:
    // 搬入：GM -> UB
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t count)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        DataCopy(xLocal, xGm[offset], count);
        DataCopy(yLocal, yGm[offset], count);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    // 计算：z = x + y（逐元素加法）
    __aicore__ inline void Compute(uint32_t count)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();
        Add(zLocal, xLocal, yLocal, count);
        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    // 搬出：UB -> GM
    __aicore__ inline void CopyOut(uint32_t offset, uint32_t count)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[offset], zLocal, count);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe *pipe;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;  // 输入 UB 队列
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueueZ;          // 输出 UB 队列
    GlobalTensor<half> xGm, yGm, zGm;                       // GM 张量句柄（float16）

    uint32_t total = 0;      // 本核处理的数据总长度（元素数）
    uint32_t tileNum = 0;    // 本核切分出的 tile 数
    uint32_t tailCount = 0;  // 最后一个 tile 的元素数（可能不足 TILE_LENGTH）
};

/**
 * 核函数入口
 * 参数顺序（框架要求）：输入(x, y)、输出(z)、workspace、tiling
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);  // 本算子只使用 Vector 核
    REGISTER_TILING_DEFAULT(AddCustomTilingData);    // 注册 Tiling 结构体类型
    GET_TILING_DATA(tilingData, tiling);             // 反序列化 Host 传入的 Tiling 数据

    TPipe pipe;
    KernelAddCustom op;
    op.Init(x, y, z, &tilingData, &pipe);
    op.Process();
}

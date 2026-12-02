/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Kernel 侧实现：z = x + y（逐元素加法）
 *
 * 输入 x、y：2D [N2, N1]，float16(half)，ND
 * 输出 z：   2D [N2, N1]，float16(half)，ND
 *
 * 实现策略：
 *   - 多核并行：总元素量按 BLOCK_DIM 个核均分（32B 对齐），每个核处理连续数据片；
 *   - 双缓冲：CopyIn / Compute / CopyOut 三级流水，搬运与计算重叠；
 *   - 分块处理：每核按 TILE_LENGTH 个元素切 tile，仅每核最后一个 tile 可能不足 TILE_LENGTH。
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2; // 每个队列中的张量数量（用于双缓冲）

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    /**
     * @brief 初始化函数：计算本核数据切片，初始化 Pipe / Queue / GlobalTensor
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength, uint32_t tileNum)
    {
        (void)tileNum; // 实际 tile 数由 Kernel 按本核真实数据长度动态计算
        this->totalLength = totalLength;
        // 参与计算的核数
        uint32_t coreNum = GetBlockNum();
        // 每核平均元素数（向上取整），对齐 32B，与 Host 侧切分策略保持一致
        uint32_t coreLength = (totalLength + coreNum - 1) / coreNum;
        coreLength = (coreLength + optiling::ALIGN_ELEMS - 1) / optiling::ALIGN_ELEMS * optiling::ALIGN_ELEMS;
        // 本核数据起始偏移
        this->coreOffset = coreLength * GetBlockIdx();
        // 本核实际数据长度（最后一个核可能更短；数据耗尽则为 0）
        if (this->coreOffset >= totalLength) {
            this->coreLength = 0;
        } else {
            uint32_t remain = totalLength - this->coreOffset;
            this->coreLength = (remain < coreLength) ? remain : coreLength;
        }
        // 本核实际处理 tile 数（向上取整）
        this->realTileNum = (this->coreLength + optiling::TILE_LENGTH - 1) / optiling::TILE_LENGTH;
        if (this->coreLength == 0) {
            // 本核无数据可处理，无需初始化缓冲区
            return;
        }
        // 设置输入输出 Global Tensor 的 Global Memory 地址（本核切片）
        xGm.SetGlobalBuffer((__gm__ half*)x + this->coreOffset, this->coreLength);
        yGm.SetGlobalBuffer((__gm__ half*)y + this->coreOffset, this->coreLength);
        zGm.SetGlobalBuffer((__gm__ half*)z + this->coreOffset, this->coreLength);
        // pipe alloc memory to queue, the unit is Bytes
        pipe.InitBuffer(inQueueX, BUFFER_NUM, optiling::TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, optiling::TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, optiling::TILE_LENGTH * sizeof(half));
    }

    /**
     * @brief 核心处理函数：CopyIn -> Compute -> CopyOut 三级流水
     */
    __aicore__ inline void Process()
    {
        // 由于双缓冲机制，循环次数需翻倍
        int32_t loopCount = this->realTileNum * BUFFER_NUM;
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    /**
     * @brief 获取指定 tile 的实际数据长度（最后一个 tile 可能小于 TILE_LENGTH）
     */
    __aicore__ inline uint32_t GetTileLen(uint32_t tileIdx)
    {
        uint32_t offset = tileIdx * optiling::TILE_LENGTH;
        uint32_t remain = this->coreLength - offset;
        return (remain < optiling::TILE_LENGTH) ? remain : optiling::TILE_LENGTH;
    }

    /**
     * @brief 数据搬运：Global Memory -> Unified Buffer (UB)
     */
    __aicore__ inline void CopyIn(uint32_t i)
    {
        uint32_t idx = i % this->realTileNum;
        uint32_t len = GetTileLen(idx);
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        uint32_t offset = idx * optiling::TILE_LENGTH;
        DataCopy(xLocal, xGm[offset], len);
        DataCopy(yLocal, yGm[offset], len);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    /**
     * @brief 核心计算：z = x + y（逐元素加法）
     */
    __aicore__ inline void Compute(uint32_t i)
    {
        uint32_t len = GetTileLen(i % this->realTileNum);
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();
        Add(zLocal, xLocal, yLocal, len);
        outQueueZ.EnQue(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    /**
     * @brief 数据搬运：Unified Buffer (UB) -> Global Memory
     */
    __aicore__ inline void CopyOut(uint32_t i)
    {
        uint32_t idx = i % this->realTileNum;
        uint32_t len = GetTileLen(idx);
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        uint32_t offset = idx * optiling::TILE_LENGTH;
        DataCopy(zGm[offset], zLocal, len);
        outQueueZ.FreeTensor(zLocal);
    }

    uint32_t totalLength = 0; // 总计算元素数
    uint32_t coreLength = 0;  // 本核实际数据长度
    uint32_t coreOffset = 0;  // 本核数据起始偏移
    uint32_t realTileNum = 0; // 本核实际处理 tile 数

    TPipe pipe;                                   // Pipe 内存管理对象
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;  // 输入 x 数据队列
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueY;  // 输入 y 数据队列
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ; // 输出 z 数据队列
    GlobalTensor<half> xGm; // 输入 x 全局内存对象
    GlobalTensor<half> yGm; // 输入 y 全局内存对象
    GlobalTensor<half> zGm; // 输出 z 全局内存对象
};

/**
 * @brief 算子核函数入口
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    // 获取 Host 侧传入的 Tiling 参数
    GET_TILING_DATA(tiling_data, tiling);
    // 初始化算子类
    KernelAdd op;
    // 算子类的初始化函数，完成内存初始化相关工作
    op.Init(x, y, z, tiling_data.totalLength, tiling_data.tileNum);
    // 完成算子实现的核心逻辑
    op.Process();
}

/**
 * @file    add_custom.cpp
 * @brief   add_custom 算子 Kernel 侧实现（Ascend C）
 *
 * 算子功能：z = x + y（逐元素加法）
 *
 * 实现流程（搬入 -> 计算 -> 搬出）：
 *  1. 多核切分：各 AI Core 依据 GetBlockIdx()/GetBlockNum() 均分总数据，
 *     每核分配长度对齐到 16 个 FP16 元素（32 字节），保证各核起始偏移满足
 *     DataCopy 的 32B 对齐要求；
 *  2. 核内切块：每核数据按 TILE_LENGTH 个元素切块，经
 *     GM -> UB -> Vector 计算 -> UB -> GM 的流水完成逐元素加法；
 *  3. 尾部处理：某核数据尾部不足 16 个元素（32B）时，逐元素标量处理，
 *     避免 DataCopy 向下取整造成的数据丢失。
 */
#include <algorithm>
#include <cstdint>

#include "kernel_operator.h"
#include "../op_host/inc/add_custom_tiling.h"

using namespace AscendC;

/** 单核单次处理的数据块长度（元素个数）：16384 * 2B = 32KB，满足 32B 对齐 */
constexpr uint32_t TILE_LENGTH = 16384;

/** 32 字节对齐对应的 FP16 元素个数（32B / 2B = 16） */
constexpr uint32_t ALIGN_ELEM = 32 / sizeof(half);

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    /**
     * @brief 初始化：完成多核切分与队列 Buffer 分配
     *
     * @param x 输入张量 x 的 GM 地址
     * @param y 输入张量 y 的 GM 地址
     * @param z 输出张量 z 的 GM 地址
     * @param totalLength 待处理数据总元素个数
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength)
    {
        const uint32_t coreCount = AscendC::GetBlockNum();
        const uint32_t coreIndex = AscendC::GetBlockIdx();

        // 多核切分：总量先对齐到 32B，再均分，每核长度再对齐到 32B
        const uint32_t alignedTotal = (totalLength + ALIGN_ELEM - 1u) / ALIGN_ELEM * ALIGN_ELEM;
        this->coreCalCount = (alignedTotal + coreCount - 1u) / coreCount;
        this->coreCalCount = (this->coreCalCount + ALIGN_ELEM - 1u) / ALIGN_ELEM * ALIGN_ELEM;

        this->coreOffset = coreIndex * this->coreCalCount;
        this->calCount = (this->coreOffset < totalLength) ?
            std::min(this->coreCalCount, totalLength - this->coreOffset) : 0u;

        xGm.SetGlobalBuffer((__gm__ half *)x, totalLength);
        yGm.SetGlobalBuffer((__gm__ half *)y, totalLength);
        zGm.SetGlobalBuffer((__gm__ half *)z, totalLength);

        // 为各队列分配 Buffer（单位：字节）
        pipe.InitBuffer(inQueueX, 1, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(inQueueY, 1, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(outQueueZ, 1, TILE_LENGTH * sizeof(half));
    }

    /**
     * @brief 核心处理：循环执行 搬入 -> 计算 -> 搬出；
     *        尾部不足 32B 时逐元素标量处理
     */
    __aicore__ inline void Process()
    {
        uint32_t offset = 0;
        while (offset < this->calCount) {
            const uint32_t remainCount = this->calCount - offset;
            // 数据块长度向下取整到 16 个元素（32B），满足 DataCopy/Add 的对齐约束
            const uint32_t tileCount = std::min(TILE_LENGTH, (remainCount / ALIGN_ELEM) * ALIGN_ELEM);
            if (tileCount > 0) {
                CopyIn(offset, tileCount);
                Compute(tileCount);
                CopyOut(offset, tileCount);
            }
            offset += tileCount;
            // 尾部不足 16 个元素：逐元素标量处理
            if (remainCount % ALIGN_ELEM != 0) {
                TailCompute(offset, remainCount % ALIGN_ELEM);
                break;
            }
        }
    }

private:
    /** @brief 搬入：x、y 数据块从 GM 搬运到 UB */
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t count)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        DataCopy(xLocal, xGm[this->coreOffset + offset], count);
        DataCopy(yLocal, yGm[this->coreOffset + offset], count);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    /** @brief 计算：z = x + y（Vector 引擎逐元素加法） */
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

    /** @brief 搬出：z 数据块从 UB 搬运回 GM */
    __aicore__ inline void CopyOut(uint32_t offset, uint32_t count)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[this->coreOffset + offset], zLocal, count);
        outQueueZ.FreeTensor(zLocal);
    }

    /**
     * @brief 尾部处理：不足 32B 的元素逐元素计算 z = x + y
     *
     * @param offset 相对当前核起始位置的元素偏移
     * @param count  尾部元素个数（< ALIGN_ELEM）
     */
    __aicore__ inline void TailCompute(uint32_t offset, uint32_t count)
    {
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t idx = this->coreOffset + offset + i;
            zGm.SetValue(idx, xGm.GetValue(idx) + yGm.GetValue(idx));
        }
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inQueueX;    // x 数据 UB 队列
    TQue<QuePosition::VECIN, 1> inQueueY;    // y 数据 UB 队列
    TQue<QuePosition::VECOUT, 1> outQueueZ;  // z 数据 UB 队列
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    GlobalTensor<half> zGm;
    uint32_t coreCalCount;  // 每核分配的元素个数（已按 32B 对齐）
    uint32_t coreOffset;    // 当前核在全局数据中的起始偏移（元素）
    uint32_t calCount;      // 当前核实际计算元素个数
};

/**
 * @brief add_custom 核函数入口
 *
 * @param x 输入张量 x（GM）
 * @param y 输入张量 y（GM）
 * @param z 输出张量 z（GM）
 * @param workspace workspace 地址（本算子未使用）
 * @param tiling Tiling 参数（GM）
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    AscendC::InitSocState();

    // 注册 Tiling 结构体类型，并将 Tiling 参数反序列化为结构体实例
    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);

    KernelAdd op;
    op.Init(x, y, z, tilingData.totalLength);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}

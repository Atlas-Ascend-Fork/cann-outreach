/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Kernel 侧实现（Ascend C）
 *
 * 功能：z = x + y，逐元素加法；float16、ND、2 维 [N2, N1]。
 *
 * 实现要点：
 *   1. 多核并行：Host 侧把全局数据切成 totalTiles 个 tile，按 tilesPerCore 均分到
 *      blockDim 个 AI Core，每核处理连续的一段 tile；核间无数据依赖，无需同步。
 *   2. 核内流水：TQue 双缓冲（BUFFER_NUM = 2），搬入（MTE2）→ 计算（V）→ 搬出（MTE3）
 *      三段重叠执行，隐藏访存时延。
 *   3. 尾块处理：仅最后一个 tile 可能不足 tileLength。整块用 DataCopy（长度天然 32B
 *      对齐、性能最优），尾块用 DataCopyPad 精确搬运，避免读写越界。
 */

#include "kernel_operator.h"

// 与 Host 侧共享的 tiling 数据结构（相对路径引用，两侧定义唯一）。
#include "../op_host/add_custom_tiling.h"

using namespace AscendC;

namespace {
// 双缓冲深度：1 块在算、1 块在搬，形成流水。
constexpr int32_t BUFFER_NUM = 2;
}  // namespace

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}

    /**
     * @brief 初始化：切分当前核的数据范围并申请片上内存
     * @param x,y,z          Global Memory 上的输入 / 输出首地址
     * @param totalLength    元素总数 N2 * N1
     * @param tileLength     单个 tile 的元素数
     * @param tilesPerCore   每个核负责的 tile 个数
     * @param totalTiles     全局 tile 总数
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength,
                                uint32_t tileLength, uint32_t tilesPerCore, uint32_t totalTiles)
    {
        totalLength_ = totalLength;
        tileLength_ = tileLength;
        tilesPerCore_ = tilesPerCore;
        totalTiles_ = totalTiles;

        // 当前核负责的 tile 区间：[startTile_, startTile_ + tileCount_)
        startTile_ = static_cast<uint32_t>(GetBlockIdx()) * tilesPerCore_;
        if (startTile_ >= totalTiles_) {
            tileCount_ = 0U;  // 该核无任务（tile 数不足以铺满所有核时出现）
        } else {
            const uint32_t remainTiles = totalTiles_ - startTile_;
            tileCount_ = (remainTiles < tilesPerCore_) ? remainTiles : tilesPerCore_;
        }

        // 本核数据在 GM 上的起始元素下标；clamp 到末尾，保证空闲核不会越界寻址。
        uint32_t startElement = startTile_ * tileLength_;
        if (startElement > totalLength_) {
            startElement = totalLength_;
        }
        const uint32_t blockElements = totalLength_ - startElement;

        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x) + startElement, blockElements);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y) + startElement, blockElements);
        zGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(z) + startElement, blockElements);

        // 每块 tile 占 tileLength_ 个 half；tileLength_ 为 32B 对齐值，
        // 因此双缓冲内每块起始地址仍满足 32B 对齐要求。
        pipe_.InitBuffer(inQueueX_, BUFFER_NUM, tileLength_ * sizeof(half));
        pipe_.InitBuffer(inQueueY_, BUFFER_NUM, tileLength_ * sizeof(half));
        pipe_.InitBuffer(outQueueZ_, BUFFER_NUM, tileLength_ * sizeof(half));
    }

    /**
     * @brief 主流程：逐 tile 执行 搬入 / 计算 / 搬出
     */
    __aicore__ inline void Process()
    {
        for (uint32_t progress = 0U; progress < tileCount_; ++progress) {
            CopyIn(progress);
            Compute(progress);
            CopyOut(progress);
        }
    }

private:
    /**
     * @brief 取第 progress 个 tile 实际需要处理的元素数（尾块小于 tileLength_）
     */
    __aicore__ inline uint32_t GetTileElementCount(uint32_t progress) const
    {
        const uint32_t tileStart = (startTile_ + progress) * tileLength_;
        const uint32_t remain = totalLength_ - tileStart;
        return (remain < tileLength_) ? remain : tileLength_;
    }

    /**
     * @brief 搬入：Global Memory -> UB
     */
    __aicore__ inline void CopyIn(uint32_t progress)
    {
        const uint32_t offset = progress * tileLength_;
        const uint32_t elementCount = GetTileElementCount(progress);

        LocalTensor<half> xLocal = inQueueX_.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY_.AllocTensor<half>();

        if (elementCount == tileLength_) {
            // 整块：长度 32B 对齐，走标准 DataCopy
            DataCopy(xLocal, xGm_[offset], elementCount);
            DataCopy(yLocal, yGm_[offset], elementCount);
        } else {
            // 尾块：长度可能不是 32B 整数倍，用 DataCopyPad 按字节精确搬运
            DataCopyExtParams copyParams;
            copyParams.blockCount = 1U;
            copyParams.blockLen = elementCount * static_cast<uint32_t>(sizeof(half));
            copyParams.srcStride = 0U;
            copyParams.dstStride = 0U;

            DataCopyPadExtParams<half> padParams;
            padParams.isPad = false;
            padParams.leftPadding = 0U;
            padParams.rightPadding = 0U;
            padParams.paddingValue = static_cast<half>(0);

            DataCopyPad(xLocal, xGm_[offset], copyParams, padParams);
            DataCopyPad(yLocal, yGm_[offset], copyParams, padParams);
        }

        inQueueX_.EnQue(xLocal);
        inQueueY_.EnQue(yLocal);
    }

    /**
     * @brief 计算：z = x + y（UB 内逐元素向量加法）
     */
    __aicore__ inline void Compute(uint32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX_.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY_.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ_.AllocTensor<half>();

        Add(zLocal, xLocal, yLocal, GetTileElementCount(progress));

        outQueueZ_.EnQue<half>(zLocal);
        inQueueX_.FreeTensor(xLocal);
        inQueueY_.FreeTensor(yLocal);
    }

    /**
     * @brief 搬出：UB -> Global Memory
     */
    __aicore__ inline void CopyOut(uint32_t progress)
    {
        const uint32_t offset = progress * tileLength_;
        const uint32_t elementCount = GetTileElementCount(progress);

        LocalTensor<half> zLocal = outQueueZ_.DeQue<half>();

        if (elementCount == tileLength_) {
            DataCopy(zGm_[offset], zLocal, elementCount);
        } else {
            DataCopyExtParams copyParams;
            copyParams.blockCount = 1U;
            copyParams.blockLen = elementCount * static_cast<uint32_t>(sizeof(half));
            copyParams.srcStride = 0U;
            copyParams.dstStride = 0U;
            DataCopyPad(zGm_[offset], zLocal, copyParams);
        }

        outQueueZ_.FreeTensor(zLocal);
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueY_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ_;

    GlobalTensor<half> xGm_;  // 输入 x 的本核数据切片
    GlobalTensor<half> yGm_;  // 输入 y 的本核数据切片
    GlobalTensor<half> zGm_;  // 输出 z 的本核数据切片

    uint32_t totalLength_ = 0U;    // 元素总数
    uint32_t tileLength_ = 0U;     // 单 tile 元素数
    uint32_t tilesPerCore_ = 0U;   // 每核 tile 数
    uint32_t totalTiles_ = 0U;     // 全局 tile 总数
    uint32_t startTile_ = 0U;      // 本核起始 tile 下标
    uint32_t tileCount_ = 0U;      // 本核实际 tile 个数
};

/**
 * @brief Kernel 入口
 *
 * 参数顺序遵循框架约定：输入 GM_ADDR（x、y）→ 输出 GM_ADDR（z）→ workspace → tiling，
 * 函数名与算子名保持一致（add_custom）。
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);

    // 空张量等异常入参：Host 侧已拦截，此处兜底直接返回，避免申请 0 长度缓冲。
    if ((tilingData.totalLength == 0U) || (tilingData.tileLength == 0U) ||
        (tilingData.totalTiles == 0U)) {
        return;
    }

    KernelAddCustom op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileLength, tilingData.tilesPerCore,
            tilingData.totalTiles);
    op.Process();
}

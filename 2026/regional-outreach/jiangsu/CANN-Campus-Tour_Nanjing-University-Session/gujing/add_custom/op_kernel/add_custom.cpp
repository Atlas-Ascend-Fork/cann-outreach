/**
 * @file  add_custom.cpp
 * @brief add_custom 算子 Kernel 侧实现（Ascend C）。
 *
 * 功能：对两个 float16 张量 x、y 做逐元素加法，结果写入 z，即 z = x + y。
 * 输入/输出均为 ND 格式，逻辑 Shape 为 2 维 [N2, N1]，在内存中连续存放，
 * 因此 Kernel 侧统一视为长度为 N2 * N1 的连续向量处理（Vector 搬运 + Vector 计算）。
 *
 * 数据流（单核）：
 *   GM(x) --MTE2--> UB(xLocal) \
 *                               --> Vector Add --> UB(zLocal) --MTE3--> GM(z)
 *   GM(y) --MTE2--> UB(yLocal) /
 *
 * 性能设计：
 *   - 双缓冲（BUFFER_NUM = 2）：CopyIn / Compute / CopyOut 三级流水，隐藏搬运时延；
 *   - 对齐快路径：整 tile 且 GM 起点 32B 对齐时走 DataCopy，单条指令完成整块搬运。
 *     本工程的 Host 侧已把 totalLength 与 blockLength 都对齐到 16 元素，因此实际运行时
 *     所有 tile 都命中快路径；DataCopyPad 分支仅作为 tiling 参数来自外部来源时的安全兜底；
 *   - 大 tile：tile 上限由 UB 预算推导（10912 元素），减少单核内循环与同步次数；
 *   - 不做标量 for 循环逐元素计算，计算全部由向量指令 Add 完成。
 */

#include "kernel_operator.h"

#include "add_custom_tiling.h"

using namespace AscendC;

namespace {

/** @brief 队列深度：2 表示开启双缓冲。 */
constexpr int32_t BUFFER_NUM = 2;

/** @brief 对齐粒度（元素数），用于计算带 padding 的 UB 缓冲区大小。 */
constexpr uint32_t ALIGN_ELEM_NUM = ADD_CUSTOM_ALIGN_ELEM_NUM;

/** @brief 取较小值（Kernel 侧避免引入 std 库的标量版本）。 */
__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b)
{
    return (a < b) ? a : b;
}

/**
 * @brief add_custom 的向量计算类。
 *
 * 生命周期：Init() -> Process()，由核函数负责实例化与调用。
 */
class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    /**
     * @brief 初始化 GM 缓冲区视图、计算本核处理区间并分配 UB 队列。
     *
     * @param [in] x     输入 x 的 GM 地址
     * @param [in] y     输入 y 的 GM 地址
     * @param [in] z     输出 z 的 GM 地址
     * @param [in] tiling 由 Host 侧下发的 tiling 参数
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const AddCustomTilingData& tiling)
    {
        this->totalLength = tiling.totalLength;
        this->tileLength = tiling.tileLength;
        this->blockLength = tiling.blockLength;

        const uint32_t blockIdx = GetBlockIdx();
        this->startOffset = blockIdx * this->blockLength;

        // 越界核直接空转（Shape 较小、核数富余时会出现）
        if (this->startOffset >= this->totalLength) {
            this->coreLength = 0;
            return;
        }
        this->coreLength = MinU32(this->blockLength, this->totalLength - this->startOffset);

        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x) + this->startOffset, this->coreLength);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y) + this->startOffset, this->coreLength);
        zGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(z) + this->startOffset, this->coreLength);

        // UB 分配：tile 长度 + 一个 DataBlock 的 padding 余量，满足 DataCopyPad 的 UB 对齐要求
        const uint32_t ubElemNum = this->tileLength + ALIGN_ELEM_NUM;
        pipe.InitBuffer(inQueueX, BUFFER_NUM, ubElemNum * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, ubElemNum * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, ubElemNum * sizeof(half));
    }

    /**
     * @brief 主流程：按 tile 循环，三级流水搬运与计算。
     */
    __aicore__ inline void Process()
    {
        if (this->coreLength == 0) {
            return;
        }
        const uint32_t loopCount = (this->coreLength + this->tileLength - 1) / this->tileLength;
        for (uint32_t i = 0; i < loopCount; ++i) {
            const uint32_t offset = i * this->tileLength;
            const uint32_t curLength = MinU32(this->tileLength, this->coreLength - offset);
            CopyIn(offset, curLength);
            Compute(curLength);
            CopyOut(offset, curLength);
        }
    }

private:
    /**
     * @brief 判断一个 tile 是否可以走对齐 DataCopy 快路径。
     *
     * 条件：搬运长度是 32B 的整数倍，且该 tile 在 GM 中的全局起点 32B 对齐。
     * Host 侧已把 totalLength 与 blockLength 都对齐到 16 元素，因此本工程运行时全部 tile
     * 都命中快路径；这里仍在 Kernel 侧独立判定，保证即使 tiling 参数来自其它来源
     * （长度或起点不对齐）也不会误用对齐指令，而是安全回退到 DataCopyPad。
     */
    __aicore__ inline bool IsAlignedTile(uint32_t offset, uint32_t curLength) const
    {
        return (curLength % ALIGN_ELEM_NUM == 0) && ((this->startOffset + offset) % ALIGN_ELEM_NUM == 0);
    }

    /**
     * @brief MTE2：把 x、y 的一个 tile 从 GM 搬到 UB。
     *
     * 快路径：整 tile 且对齐 → DataCopy，单条指令完成整块搬运；
     * 慢路径：尾 tile 长度/起点不满足对齐 → DataCopyPad，按字节长度精确搬运。
     */
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t curLength)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();

        if (IsAlignedTile(offset, curLength)) {
            DataCopy(xLocal, xGm[offset], curLength);
            DataCopy(yLocal, yGm[offset], curLength);
        } else {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(curLength * sizeof(half)), 0, 0, 0};
            // 不做 padding：curLength 已精确表达本次搬运长度，UB 中多余部分不参与写回
            DataCopyPadExtParams<half> padParams{};
            DataCopyPad(xLocal, xGm[offset], copyParams, padParams);
            DataCopyPad(yLocal, yGm[offset], copyParams, padParams);
        }

        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    /**
     * @brief Vector：z = x + y，整块向量化计算。
     */
    __aicore__ inline void Compute(uint32_t curLength)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        Add(zLocal, xLocal, yLocal, curLength);

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    /**
     * @brief MTE3：把结果 tile 从 UB 写回 GM（快/慢路径判定与 CopyIn 一致）。
     */
    __aicore__ inline void CopyOut(uint32_t offset, uint32_t curLength)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();

        if (IsAlignedTile(offset, curLength)) {
            DataCopy(zGm[offset], zLocal, curLength);
        } else {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(curLength * sizeof(half)), 0, 0, 0};
            DataCopyPad(zGm[offset], zLocal, copyParams);
        }

        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;

    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;

    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    GlobalTensor<half> zGm;

    uint32_t totalLength = 0;
    uint32_t blockLength = 0;
    uint32_t tileLength = 0;
    uint32_t startOffset = 0;
    uint32_t coreLength = 0;
};

}  // namespace

/**
 * @brief add_custom 核函数入口。
 *
 * @param [in] x      输入张量 x 的 GM 地址（float16，ND）
 * @param [in] y      输入张量 y 的 GM 地址（float16，ND）
 * @param [out] z     输出张量 z 的 GM 地址（float16，ND）
 * @param [in] tiling Host 侧计算的 tiling 参数
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, AddCustomTilingData tiling)
{
    KernelAdd op;
    op.Init(x, y, z, tiling);
    op.Process();
}

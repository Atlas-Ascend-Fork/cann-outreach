/**
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 *
 * add_custom 算子核函数（Kernel）—— Ascend C
 *
 * 功能  : 逐元素加法  z = x + y
 * 输入  : x, y  float16, ND, 2 维 [N2, N1]
 * 输出  : z     float16, ND, 2 维 [N2, N1]
 *
 * 实现要点:
 *   - ND 格式 2 维数据在 GM 中连续存放, 等价于 N2*N1 个元素的 flat 向量,
 *     因此按"总元素数"做核间 / 核内切分, 无需单独处理行列。
 *   - 核间并行: 每个 AI Core 按 blockLength 领取自己的数据段, 段起点
 *     32 字节对齐（由 Host 侧 tiling 保证）。
 *   - 核内并行: 每段再按 tileLength 分块, 双缓冲（BUFFER_NUM=2）流水。
 *   - 尾块安全: DataCopyPad 处理不足 32 字节的最后一块, 支持任意
 *     totalLength（含非 16 元素整数倍、含 0）。
 *   - 三阶段流水: CopyIn(GM->UB) -> Compute(Add) -> CopyOut(UB->GM)。
 */

#include <cstdint>

#include "add_custom_tiling.h"
#include "kernel_operator.h"

using namespace AscendC;

namespace {

constexpr uint32_t kBufferNum = 2U;                       // 双缓冲
constexpr uint32_t kFloat16ElementsPerBlock = 32U / sizeof(uint16_t);  // 16

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() = default;

    // 初始化: 领取本核数据段 -> 设置 GM 视图 -> 分配 UB 缓冲
    __aicore__ inline void Init(
        GM_ADDR x,
        GM_ADDR y,
        GM_ADDR z,
        const AddCustomTilingData& tilingData)
    {
        totalLength_ = tilingData.totalLength;
        blockLength_ = tilingData.blockLength;
        tileLength_ = tilingData.tileLength;

        // 本核起始偏移与有效长度（核间并行, 末核可能不足一整块）。
        const uint64_t blockStart =
            static_cast<uint64_t>(GetBlockIdx()) * static_cast<uint64_t>(blockLength_);
        if (blockStart < totalLength_) {
            const uint64_t remain = static_cast<uint64_t>(totalLength_) - blockStart;
            currentBlockLength_ = static_cast<uint32_t>(
                remain < static_cast<uint64_t>(blockLength_) ? remain : blockLength_);
        } else {
            currentBlockLength_ = 0U;
        }

        xGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(x) + blockStart, currentBlockLength_);
        yGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(y) + blockStart, currentBlockLength_);
        zGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(z) + blockStart, currentBlockLength_);

        // UB 缓冲按 tileLength 分配, 单位字节; 双缓冲提升流水效率。
        pipe_.InitBuffer(inQueueX_, kBufferNum, tileLength_ * sizeof(half));
        pipe_.InitBuffer(inQueueY_, kBufferNum, tileLength_ * sizeof(half));
        pipe_.InitBuffer(outQueueZ_, kBufferNum, tileLength_ * sizeof(half));
    }

    // 主流程: 本核数据段按 tileLength 分块, 逐块三阶段流水。
    __aicore__ inline void Process()
    {
        if (currentBlockLength_ == 0U) {
            return;
        }

        const uint32_t loopCount =
            currentBlockLength_ / tileLength_ +
            static_cast<uint32_t>(currentBlockLength_ % tileLength_ != 0U);
        for (uint32_t index = 0U; index < loopCount; ++index) {
            const uint32_t offset = index * tileLength_;
            const uint32_t remaining = currentBlockLength_ - offset;
            const uint32_t processLength =
                remaining < tileLength_ ? remaining : tileLength_;

            CopyIn(offset, processLength);
            Compute(processLength);
            CopyOut(offset, processLength);
        }
    }

private:
    // GM -> UB: 搬入本块输入（DataCopyPad 支持非对齐尾块）。
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t length)
    {
        LocalTensor<half> xLocal = inQueueX_.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY_.AllocTensor<half>();

        const uint32_t byteLength = length * static_cast<uint32_t>(sizeof(half));
        const DataCopyExtParams copyParams{1U, byteLength, 0U, 0U, 0U};
        const DataCopyPadExtParams<half> padParams{true, 0U, 0U, 0};

        DataCopyPad(xLocal, xGm_[offset], copyParams, padParams);
        DataCopyPad(yLocal, yGm_[offset], copyParams, padParams);

        inQueueX_.EnQue(xLocal);
        inQueueY_.EnQue(yLocal);
    }

    // 向量加法: z = x + y。
    // 向量指令以 32 字节块为单位, 末块补齐到整块计算;
    // 补齐部分为 pad 值, CopyOut 只写回有效字节, 不影响结果。
    __aicore__ inline void Compute(uint32_t length)
    {
        LocalTensor<half> xLocal = inQueueX_.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY_.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ_.AllocTensor<half>();

        const uint32_t computeLength =
            (length + kFloat16ElementsPerBlock - 1U) /
            kFloat16ElementsPerBlock * kFloat16ElementsPerBlock;
        Add(zLocal, xLocal, yLocal, computeLength);

        outQueueZ_.EnQue<half>(zLocal);
        inQueueX_.FreeTensor(xLocal);
        inQueueY_.FreeTensor(yLocal);
    }

    // UB -> GM: 只写回本块有效字节。
    __aicore__ inline void CopyOut(uint32_t offset, uint32_t length)
    {
        LocalTensor<half> zLocal = outQueueZ_.DeQue<half>();
        const DataCopyExtParams copyParams{
            1U,
            length * static_cast<uint32_t>(sizeof(half)),
            0U,
            0U,
            0U
        };
        DataCopyPad(zGm_[offset], zLocal, copyParams);
        outQueueZ_.FreeTensor(zLocal);
    }

private:
    TPipe pipe_;
    TQue<TPosition::VECIN, kBufferNum> inQueueX_;
    TQue<TPosition::VECIN, kBufferNum> inQueueY_;
    TQue<TPosition::VECOUT, kBufferNum> outQueueZ_;
    GlobalTensor<half> xGm_;
    GlobalTensor<half> yGm_;
    GlobalTensor<half> zGm_;
    uint32_t totalLength_ = 0U;
    uint32_t blockLength_ = 0U;
    uint32_t tileLength_ = 0U;
    uint32_t currentBlockLength_ = 0U;
};

}  // namespace

// 算子核函数入口。
// 参数顺序固定为: 输入(x, y), 输出(z), workspace, tiling, 请勿调整。
extern "C" __global__ __aicore__ void add_custom(
    GM_ADDR x,
    GM_ADDR y,
    GM_ADDR z,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    (void)workspace;  // 本算子不使用 workspace。

    // 反序列化 tiling 参数为 AddCustomTilingData 结构体。
    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);

    KernelAddCustom op;
    op.Init(x, y, z, tilingData);
    op.Process();
}
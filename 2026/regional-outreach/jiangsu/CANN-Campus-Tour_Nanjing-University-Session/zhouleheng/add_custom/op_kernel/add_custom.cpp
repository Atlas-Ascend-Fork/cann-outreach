/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Kernel 侧实现（Ascend C）：z = x + y。
 *
 * 数据规格：
 *   - x、y：2 维 shape [N2, N1]，float16，ND 格式
 *   - z   ：与输入同 shape、同 dtype
 *
 * 实现要点：
 *   1. 按 AI Core 切分：第 i 个核处理 [i * perCoreLength, ...) 区间，
 *      区间长度取 min(perCoreLength, totalLength - i * perCoreLength)；
 *   2. 每个核内部再按 tileLength 分块，采用 TQue 双缓冲做 Ping-Pong 流水；
 *   3. 使用 DataCopyPad 完成 GM <-> UB 搬运，可支持最后一维长度非 32B 对齐的场景。
 */

#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr int32_t kBufferNum = 2;    // 队列深度：双缓冲
constexpr uint32_t kAlignNum = 16U;  // float16 下 32B 对齐的元素个数
}  // namespace

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}

    /**
     * @brief 初始化 GM 视图与 UB 队列
     * @param x             x 的 GM 地址
     * @param y             y 的 GM 地址
     * @param z             z 的 GM 地址
     * @param totalLength   元素总数（N2 * N1）
     * @param perCoreLength 每个 AI Core 负责的元素个数上限（16 元素对齐）
     * @param tileLength    单次循环处理元素个数（16 元素对齐）
     * @param tileNum       每个 AI Core 上最多循环次数
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength,
                                uint32_t perCoreLength, uint32_t tileLength, uint32_t tileNum)
    {
        this->totalLength = totalLength;
        this->tileLength = tileLength;
        this->tileNum = tileNum;
        this->blockLength = 0U;

        const uint32_t blockIdx = GetBlockIdx();
        const uint64_t start =
            static_cast<uint64_t>(blockIdx) * static_cast<uint64_t>(perCoreLength);
        if (start >= static_cast<uint64_t>(totalLength)) {
            return;  // 该 AI Core 没有数据需要处理
        }

        // 最后一个核的数据量可能小于 perCoreLength
        const uint64_t remain = static_cast<uint64_t>(totalLength) - start;
        this->blockLength = (remain < static_cast<uint64_t>(perCoreLength))
                                ? static_cast<uint32_t>(remain)
                                : perCoreLength;

        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x) + start, this->blockLength);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y) + start, this->blockLength);
        zGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(z) + start, this->blockLength);

        pipe.InitBuffer(inQueueX, kBufferNum, this->tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, kBufferNum, this->tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, kBufferNum, this->tileLength * sizeof(half));
    }

    /**
     * @brief 主流程：逐块搬运 -> 计算 -> 搬出
     */
    __aicore__ inline void Process()
    {
        if (this->blockLength == 0U) {
            return;
        }

        uint32_t offset = 0U;
        for (uint32_t i = 0U; i < this->tileNum; ++i) {
            if (offset >= this->blockLength) {
                break;  // 本核数据处理完毕
            }
            uint32_t length = this->tileLength;
            if (length > (this->blockLength - offset)) {
                length = this->blockLength - offset;  // 末块长度不足一个 tile
            }

            CopyIn(offset, length);
            Compute(length);
            CopyOut(offset, length);

            offset += length;
        }
    }

private:
    /**
     * @brief GM -> UB，搬入 x、y 的一个 tile
     */
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t length)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();

        // blockLen 以字节为单位；DataCopyPad 支持长度非 32B 对齐
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(length * sizeof(half)), 0, 0, 0};
        DataCopyPadExtParams<half> padParams{false, 0, 0, 0};

        DataCopyPad(xLocal, xGm[offset], copyParams, padParams);
        DataCopyPad(yLocal, yGm[offset], copyParams, padParams);

        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    /**
     * @brief UB 内完成 z = x + y
     */
    __aicore__ inline void Compute(uint32_t length)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        Add(zLocal, xLocal, yLocal, static_cast<int32_t>(length));

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    /**
     * @brief UB -> GM，搬出 z 的一个 tile
     */
    __aicore__ inline void CopyOut(uint32_t offset, uint32_t length)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();

        DataCopyExtParams copyParams{1, static_cast<uint32_t>(length * sizeof(half)), 0, 0, 0};
        DataCopyPad(zGm[offset], zLocal, copyParams);

        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, kBufferNum> inQueueX;
    TQue<QuePosition::VECIN, kBufferNum> inQueueY;
    TQue<QuePosition::VECOUT, kBufferNum> outQueueZ;

    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    GlobalTensor<half> zGm;

    uint32_t totalLength = 0U;
    uint32_t blockLength = 0U;  // 本核实际处理长度
    uint32_t tileLength = 0U;
    uint32_t tileNum = 0U;
};

/**
 * @brief add_custom 算子 Kernel 入口
 *
 * GET_TILING_DATA 依赖 op_host/add_custom_tiling.h 中通过
 * REGISTER_TILING_DATA_CLASS 注册的 AddCustomTilingData 结构，
 * 框架在编译 Kernel 时会依据注册信息生成对应的 tiling 读取代码。
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;  // 本算子不需要 workspace
    GET_TILING_DATA(tilingData, tiling);

    KernelAddCustom op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.perCoreLength, tilingData.tileLength,
            tilingData.tileNum);
    op.Process();
}

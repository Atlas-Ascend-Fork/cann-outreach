/**
 * @file add_custom.cpp
 * @brief AddCustom 算子 Kernel 侧实现：z = x + y
 *
 * 数据规格：float16 / ND / 2 维 [N2, N1]
 * 计算方式：将 2 维张量视为一段连续内存，按核切分后逐块（tile）做向量加法。
 *
 * 处理流程（每个核独立执行）：
 *   CopyIn(GM -> UB)  ->  Compute(向量 Add)  ->  CopyOut(UB -> GM)
 * 其中 CopyIn / CopyOut 使用 DataCopyPad，支持末块长度不足 32B 的场景。
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "add_custom_tiling_data.h"

namespace {
constexpr int32_t BUFFER_NUM = 2;                              // 每个队列的缓冲块数（双缓冲，搬运与计算流水）
constexpr uint32_t BYTE_ALIGN = 32;                            // AI Core 搬运对齐粒度：32 Byte
constexpr uint32_t HALF_PER_ALIGN = BYTE_ALIGN / sizeof(half);  // 32B 对应的 half 元素个数 = 16
}  // namespace

/**
 * @brief 逐元素加法算子（每个核运行一个实例）
 *
 * 单核负责 [start, start + coreLength) 这一段连续元素：
 *   start      = GetBlockIdx() * tiling->blockLength
 *   coreLength = min(blockLength, totalLength - start)
 * 末核负责的数据通常短于 blockLength，循环内据此提前收敛，不做无意义的空搬。
 */
class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const AddCustomTilingData *tiling)
    {
        totalLength_ = tiling->totalLength;
        tileLength_ = tiling->tileLength;
        tileNum_ = tiling->tileNum;

        // tiling 异常时直接退化为空核，避免带病执行
        if (tileLength_ == 0 || tileNum_ == 0) {
            coreLength_ = 0;
            return;
        }

        const uint32_t start = static_cast<uint32_t>(AscendC::GetBlockIdx()) * tiling->blockLength;
        if (start >= totalLength_) {
            coreLength_ = 0;  // 数据量小于核数时的空闲核
            return;
        }
        coreLength_ = (tiling->blockLength < totalLength_ - start) ? tiling->blockLength : (totalLength_ - start);

        // GlobalTensor 只覆盖本核负责的区间，后续按相对偏移访问
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x) + start, coreLength_);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y) + start, coreLength_);
        zGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(z) + start, coreLength_);

        // UB 占用：3 个队列 * 2 块 * tileLength * 2B，tileLength 上限 8192 时共 96KB
        pipe_.InitBuffer(inQueueX_, BUFFER_NUM, tileLength_ * sizeof(half));
        pipe_.InitBuffer(inQueueY_, BUFFER_NUM, tileLength_ * sizeof(half));
        pipe_.InitBuffer(outQueueZ_, BUFFER_NUM, tileLength_ * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        if (coreLength_ == 0) {
            return;
        }
        for (uint32_t i = 0; i < tileNum_; ++i) {
            const uint32_t offset = i * tileLength_;
            if (offset >= coreLength_) {
                break;  // 末核数据已处理完
            }
            uint32_t count = coreLength_ - offset;
            if (count > tileLength_) {
                count = tileLength_;
            }
            CopyIn(offset, count);
            Compute(count);
            CopyOut(offset, count);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t count)
    {
        AscendC::LocalTensor<half> xLocal = inQueueX_.AllocTensor<half>();
        AscendC::LocalTensor<half> yLocal = inQueueY_.AllocTensor<half>();

        // blockLen 以字节为单位，允许非 32B 对齐（尾块），多出的部分由 padParams 补齐
        AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(half)), 0, 0};
        AscendC::DataCopyPadExtParams<half> padParams{false, 0, 0, 0};

        AscendC::DataCopyPad(xLocal, xGm_[offset], copyParams, padParams);
        AscendC::DataCopyPad(yLocal, yGm_[offset], copyParams, padParams);

        inQueueX_.EnQue(xLocal);
        inQueueY_.EnQue(yLocal);
    }

    __aicore__ inline void Compute(uint32_t count)
    {
        AscendC::LocalTensor<half> xLocal = inQueueX_.DeQue<half>();
        AscendC::LocalTensor<half> yLocal = inQueueY_.DeQue<half>();
        AscendC::LocalTensor<half> zLocal = outQueueZ_.AllocTensor<half>();

        // 向量指令按 256B / repeat 展开，参与计算的元素数向上对齐到 32B；
        // 多算出的尾部元素落在已分配的 UB buffer 内，不会写出，结果被 CopyOut 丢弃。
        uint32_t computeCount = (count + HALF_PER_ALIGN - 1) / HALF_PER_ALIGN * HALF_PER_ALIGN;
        if (computeCount > tileLength_) {
            computeCount = tileLength_;
        }
        AscendC::Add(zLocal, xLocal, yLocal, computeCount);

        outQueueZ_.EnQue<half>(zLocal);
        inQueueX_.FreeTensor(xLocal);
        inQueueY_.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t count)
    {
        AscendC::LocalTensor<half> zLocal = outQueueZ_.DeQue<half>();
        AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(half)), 0, 0};
        AscendC::DataCopyPad(zGm_[offset], zLocal, copyParams);
        outQueueZ_.FreeTensor(zLocal);
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueX_;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueY_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueZ_;

    AscendC::GlobalTensor<half> xGm_;
    AscendC::GlobalTensor<half> yGm_;
    AscendC::GlobalTensor<half> zGm_;

    uint32_t totalLength_ = 0;  // 张量元素总数
    uint32_t tileLength_ = 0;   // 单次搬运元素数
    uint32_t tileNum_ = 0;      // 单核循环次数
    uint32_t coreLength_ = 0;   // 本核实际处理元素数
};

/**
 * @brief AddCustom 核函数入口
 *
 * @param x        输入张量 1 的 Device 地址（float16, ND, [N2, N1]）
 * @param y        输入张量 2 的 Device 地址（float16, ND, [N2, N1]）
 * @param z        输出张量的 Device 地址（float16, ND, [N2, N1]）
 * @param workspace 系统预留参数，本算子不使用（Host 侧申请大小为 0）
 * @param tiling   TilingData 的 Device 地址，布局见 AddCustomTilingData
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    GET_TILING_DATA_WITH_STRUCT(AddCustomTilingData, tilingData, tiling);

    KernelAddCustom op;
    op.Init(x, y, z, &tilingData);
    op.Process();
}

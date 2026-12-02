/**
 * add_custom 算子 Kernel 侧实现（Ascend C）
 *
 * 计算逻辑：z = x + y，逐元素相加，float16，ND 布局。
 * 执行流程：CopyIn（GM -> UB） -> Compute（UB 内 Add） -> CopyOut（UB -> GM）
 * 使用双缓冲（BUFFER_NUM = 2）让搬运和计算重叠，提高流水效率。
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;
using namespace optiling;

constexpr int32_t BUFFER_NUM = 2;

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                const AddCustomTilingData& tiling)
    {
        this->totalLength = tiling.totalLength;
        this->blockLength = tiling.blockLength;
        this->tileNum = tiling.tileNum;
        this->tileLength = tiling.tileLength;
        this->lastTileLength = tiling.lastTileLength;

        // 按核切分：每核起点 = blockIdx * blockLength
        uint32_t blockIdx = AscendC::GetBlockIdx();
        uint64_t offset = static_cast<uint64_t>(blockIdx) * this->blockLength;

        // 最后一个核可能没有完整的一整块数据，按剩余长度裁剪
        if (offset >= this->totalLength) {
            this->blockLength = 0;
        } else if (offset + this->blockLength > this->totalLength) {
            this->blockLength = this->totalLength - static_cast<uint32_t>(offset);
        }

        xGm.SetGlobalBuffer((__gm__ half*)x + offset, this->blockLength);
        yGm.SetGlobalBuffer((__gm__ half*)y + offset, this->blockLength);
        zGm.SetGlobalBuffer((__gm__ half*)z + offset, this->blockLength);

        // UB 缓冲区：每个 buffer 容纳 tileLength 个 half
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        // 本核无数据则直接返回（多核切分后尾核为空的情况）
        if (this->blockLength == 0) {
            return;
        }

        for (uint32_t i = 0; i < this->tileNum; ++i) {
            uint32_t length = this->tileLength;
            if (i == this->tileNum - 1) {
                length = this->lastTileLength;
                // 最后一核的真实数据可能比 tiling 算出的块更短
                uint64_t processed = i * static_cast<uint64_t>(this->tileLength);
                if (processed + length > this->blockLength) {
                    length = this->blockLength - static_cast<uint32_t>(processed);
                }
            }
            if (length == 0) {
                break;
            }

            CopyIn(i, length);
            Compute(i, length);
            CopyOut(i, length);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t tileIndex, uint32_t length)
    {
        AscendC::LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        AscendC::LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();

        AscendC::DataCopy(xLocal, xGm[tileIndex * this->tileLength], length);
        AscendC::DataCopy(yLocal, yGm[tileIndex * this->tileLength], length);

        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(uint32_t tileIndex, uint32_t length)
    {
        AscendC::LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        AscendC::LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        AscendC::LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        // 逐元素相加：z = x + y
        AscendC::Add(zLocal, xLocal, yLocal, static_cast<int32_t>(length));

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(uint32_t tileIndex, uint32_t length)
    {
        AscendC::LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        AscendC::DataCopy(zGm[tileIndex * this->tileLength], zLocal, length);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueX;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueY;
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> outQueueZ;
    AscendC::GlobalTensor<half> xGm;
    AscendC::GlobalTensor<half> yGm;
    AscendC::GlobalTensor<half> zGm;

    uint32_t totalLength = 0;
    uint32_t blockLength = 0;
    uint32_t tileNum = 0;
    uint32_t tileLength = 0;
    uint32_t lastTileLength = 0;
};

/**
 * Kernel 入口函数，由框架按 tiling 数据调用。
 * 采用函数指针方式注册，兼容 <<<blockDim, l2ctrl, stream>>> 的调用约定。
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelAdd op;
    op.Init(x, y, z, tilingData);
    op.Process();
}

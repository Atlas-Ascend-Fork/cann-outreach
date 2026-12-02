/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Kernel 侧实现（Ascend C）
 *
 * 在 AI Core 上对两个形状为 [N2, N1] 的 float16（ND）二维张量逐元素计算
 * z = x + y。实现思路：
 *  1. 将整张量视为连续一维缓冲区，按启动的 AI Core 数量均匀切分；
 *  2. 每个核处理自己负责的一段数据，再以固定大小的 tile 在 GM 与 UB 之间
 *     搬运，并在 UB 上完成向量加法；
 *  3. 结果 tile 写回 GM。
 */

#include "kernel_operator.h"

#include "../op_host/add_custom_tiling.h"

// 每个核单次循环处理的 tile 大小（元素个数）。
// 需为向量宽度（float16 为 32 个元素）的整数倍。
constexpr uint32_t TILE_LENGTH = 256;

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    __aicore__ inline void Init(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z, uint32_t totalLength)
    {
        const uint32_t blockNum = AscendC::GetBlockNum();
        const uint32_t blockIdx = AscendC::GetBlockIdx();

        // 每个核负责的元素数量（向上取整，最后一个核可能更少）。
        this->blockLength = (totalLength + blockNum - 1) / blockNum;
        this->startOffset = this->blockLength * blockIdx;
        // 实际处理长度：不超过 blockLength，且不越界。
        this->realLength = (this->startOffset >= totalLength)
                               ? 0
                               : ((totalLength - this->startOffset < this->blockLength)
                                      ? (totalLength - this->startOffset)
                                      : this->blockLength);
        this->tileNum = (this->realLength + TILE_LENGTH - 1) / TILE_LENGTH;

        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_X *>(x) + this->startOffset, this->realLength);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_Y *>(y) + this->startOffset, this->realLength);
        zGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_Z *>(z) + this->startOffset, this->realLength);
    }

    __aicore__ inline void Process()
    {
        if (this->realLength == 0) {
            return;
        }

        // 在 UB 上申请工作缓冲区（按最大 tile 大小分配）。
        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
        AscendC::LocalTensor<DTYPE_X> xLocal = ubAllocator.Alloc<DTYPE_X, TILE_LENGTH>();
        AscendC::LocalTensor<DTYPE_Y> yLocal = ubAllocator.Alloc<DTYPE_Y, TILE_LENGTH>();
        AscendC::LocalTensor<DTYPE_Z> zLocal = ubAllocator.Alloc<DTYPE_Z, TILE_LENGTH>();

        for (uint32_t i = 0; i < this->tileNum; ++i) {
            const uint32_t offset = i * TILE_LENGTH;
            const uint32_t curLength = (this->realLength - offset < TILE_LENGTH)
                                           ? (this->realLength - offset)
                                           : TILE_LENGTH;

            // GM -> UB：载入 x、y
            AscendC::DataCopy(xLocal, xGm[offset], curLength);
            AscendC::DataCopy(yLocal, yGm[offset], curLength);

            // UB 向量计算：z = x + y
            AscendC::Add(zLocal, xLocal, yLocal, curLength);

            // UB -> GM：写回 z
            AscendC::DataCopy(zGm[offset], zLocal, curLength);
        }
    }

private:
    AscendC::GlobalTensor<DTYPE_X> xGm;
    AscendC::GlobalTensor<DTYPE_Y> yGm;
    AscendC::GlobalTensor<DTYPE_Z> zGm;
    uint32_t blockLength = 0;
    uint32_t startOffset = 0;
    uint32_t realLength = 0;
    uint32_t tileNum = 0;
};

extern "C" __global__ __aicore__ void add_custom(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z,
                                                 __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
    AscendC::InitSocState();

    REGISTER_TILING_DEFAULT(AddCustomTilingData);  // 注册默认 Tiling 结构体类型
    GET_TILING_DATA(tilingData, tiling);           // 将 tiling 参数反序列化为结构体实例

    KernelAdd op;
    op.Init(x, y, z, tilingData.totalLength);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}

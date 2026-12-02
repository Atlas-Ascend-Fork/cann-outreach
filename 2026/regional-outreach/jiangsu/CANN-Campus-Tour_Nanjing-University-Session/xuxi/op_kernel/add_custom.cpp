/**
 * @file add_custom.cpp
 * @brief add_custom 算子核函数（Kernel）侧实现：z = x + y（逐元素相加）
 *
 * 分块策略：Host 侧将总元素数均匀划分给多个核，Kernel 侧按固定块长 TILE_LENGTH
 * 处理本核数据，尾部不足 TILE_LENGTH 的元素单独处理一遍；
 * MTE2（搬运入）-> V（计算）-> MTE3（搬运出）通过 SetFlag/WaitFlag 软件流水同步。
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

// 每次搬运/计算的元素个数，必须与 Host 侧 TILE_LENGTH 保持一致
constexpr uint32_t TILE_LENGTH = 128;

template <uint32_t TileLength>
class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    __aicore__ inline void Init(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z,
                                uint32_t totalLength, uint32_t blockNum)
    {
        ascendc_assert(blockNum != 0, "blockNum can not be zero.\n");
        this->blockNum = blockNum;
        this->blockIdx = AscendC::GetBlockIdx();

        uint32_t blockLength = totalLength / blockNum;
        this->startOffset = this->blockIdx * blockLength;
        // 最后一个核处理余数，保证各核数据量之和恰好等于 totalLength
        this->myLength = (this->blockIdx == blockNum - 1) ? (totalLength - this->startOffset) : blockLength;

        xGm.SetGlobalBuffer((__gm__ DTYPE_X *)x + this->startOffset, this->myLength);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y *)y + this->startOffset, this->myLength);
        zGm.SetGlobalBuffer((__gm__ DTYPE_Z *)z + this->startOffset, this->myLength);
    }

    __aicore__ inline void Process()
    {
        uint32_t fullTiles = this->myLength / TileLength;
        uint32_t tailLen = this->myLength % TileLength;

        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
        AscendC::LocalTensor<DTYPE_X> xLocal = ubAllocator.Alloc<DTYPE_X, TileLength>();
        AscendC::LocalTensor<DTYPE_Y> yLocal = ubAllocator.Alloc<DTYPE_Y, TileLength>();
        AscendC::LocalTensor<DTYPE_Z> zLocal = ubAllocator.Alloc<DTYPE_Z, TileLength>();

        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

        for (uint32_t i = 0; i < fullTiles; ++i) {
            ProcessTile(i * TileLength, TileLength, xLocal, yLocal, zLocal);
        }
        // 尾部处理：不足 TileLength 的部分
        if (tailLen > 0) {
            ProcessTile(fullTiles * TileLength, tailLen, xLocal, yLocal, zLocal);
        }

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }

private:
    // 处理从 offset 开始、长度为 count 个元素的一个块（MTE2 搬运入 -> V 相加 -> MTE3 搬运出）
    __aicore__ inline void ProcessTile(uint32_t offset, uint32_t count,
                                       AscendC::LocalTensor<DTYPE_X> xLocal,
                                       AscendC::LocalTensor<DTYPE_Y> yLocal,
                                       AscendC::LocalTensor<DTYPE_Z> zLocal)
    {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);

        AscendC::DataCopy(xLocal, xGm[offset], count);
        AscendC::DataCopy(yLocal, yGm[offset], count);

        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

        AscendC::Add(zLocal, xLocal, yLocal, count);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

        AscendC::DataCopy(zGm[offset], zLocal, count);

        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }

    AscendC::GlobalTensor<DTYPE_X> xGm;
    AscendC::GlobalTensor<DTYPE_Y> yGm;
    AscendC::GlobalTensor<DTYPE_Z> zGm;
    uint32_t blockNum;
    uint32_t blockIdx;
    uint32_t startOffset;
    uint32_t myLength;
};

extern "C" __global__ __aicore__ void add_custom(
    __gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z, __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
    AscendC::InitSocState();

    REGISTER_TILING_DEFAULT(AddCustomTilingData);  // 注册TilingData结构体类型
    GET_TILING_DATA(tilingData, tiling);           // 反序列化tiling参数为结构体实例

    KernelAdd<TILE_LENGTH> op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.blockNum);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}

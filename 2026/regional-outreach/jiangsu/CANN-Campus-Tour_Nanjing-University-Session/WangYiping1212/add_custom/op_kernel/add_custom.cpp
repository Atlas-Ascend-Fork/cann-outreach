/**
 * add_custom 算子核函数（Kernel）侧实现：
 * z = x + y（逐元素加法）
 *
 * 并行策略：
 *   - 多核：总数据按 ADD_CUSTOM_TILE_LENGTH 元素分块，各核按核序号（GetBlockIdx）
 *     依次领取 localBlockNum 个块（最后一个核领取剩余块）；
 *   - 单核内流水线：MTE2 搬运输入 -> Vector 单元加法 -> MTE3 搬运输出，
 *     使用 SetFlag / WaitFlag 事件完成搬运与计算间的流水同步。
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

template <uint32_t tileLength>
class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}
    __aicore__ inline void Init(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z,
                                uint32_t totalLength, uint32_t totalBlockNum, uint32_t localBlockNum)
    {
        ascendc_assert(totalBlockNum != 0, "totalBlockNum can not be zero.\n");

        // 本核起始块号与需处理的块数
        this->coreIdx = AscendC::GetBlockIdx();
        this->beginTile = this->coreIdx * localBlockNum;
        if (this->beginTile >= totalBlockNum) {
            // 数据已被前面的核分配完，本核空转
            this->tileNum = 0;
        } else {
            uint32_t remainTileNum = totalBlockNum - this->beginTile;
            this->tileNum = (remainTileNum < localBlockNum) ? remainTileNum : localBlockNum;
        }
        this->beginOffset = this->beginTile * tileLength;

        // 本核最后一个 tile 的元素个数（全局末块可能不足一个 tile）
        if (this->tileNum > 0) {
            uint32_t myLastTile = this->beginTile + this->tileNum - 1;
            this->myLastTileLength =
                (myLastTile == totalBlockNum - 1) ? (totalLength - myLastTile * tileLength) : tileLength;
        } else {
            this->myLastTileLength = 0;
        }

        // 各核只看到自己负责的数据段（空转核不绑定缓冲，避免偏移越界）
        if (this->tileNum > 0) {
            uint32_t localLength = totalLength - this->beginOffset;
            xGm.SetGlobalBuffer((__gm__ DTYPE_X *)x + this->beginOffset, localLength);
            yGm.SetGlobalBuffer((__gm__ DTYPE_Y *)y + this->beginOffset, localLength);
            zGm.SetGlobalBuffer((__gm__ DTYPE_Z *)z + this->beginOffset, localLength);
        }
    }

    __aicore__ inline void Process()
    {
        if (this->tileNum == 0) {
            return;
        }

        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
        AscendC::LocalTensor<DTYPE_X> xLocal = ubAllocator.Alloc<DTYPE_X, tileLength>();
        AscendC::LocalTensor<DTYPE_Y> yLocal = ubAllocator.Alloc<DTYPE_Y, tileLength>();
        AscendC::LocalTensor<DTYPE_Z> zLocal = ubAllocator.Alloc<DTYPE_Z, tileLength>();

        // 初始状态：MTE2 可写入 UB、MTE3 可读取 UB
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

        for (uint32_t i = 0; i < this->tileNum; i++) {
            // 末块可能不足一个 tile；其元素个数为 16 的整数倍（由 Host 侧保证）
            uint32_t copyLength = (i == this->tileNum - 1) ? this->myLastTileLength : tileLength;

            // 等待 Vector 单元使用完 UB 后，MTE2 再搬运下一块输入
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);

            AscendC::DataCopy(xLocal, xGm[i * tileLength], copyLength);
            AscendC::DataCopy(yLocal, yGm[i * tileLength], copyLength);

            // 输入搬运完成，Vector 单元可以计算
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            // 等待 MTE3 使用完 UB（上一块的输出已搬出）
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

            // Vector 单元执行逐元素加法 z = x + y
            AscendC::Add(zLocal, xLocal, yLocal, copyLength);

            // Vector 计算完成，MTE2 可搬运下一块输入、MTE3 可搬出结果
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

            AscendC::DataCopy(zGm[i * tileLength], zLocal, copyLength);

            // 输出搬运完成
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }

        // 等待所有在途搬运/计算完成
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }

private:
    AscendC::GlobalTensor<DTYPE_X> xGm;
    AscendC::GlobalTensor<DTYPE_Y> yGm;
    AscendC::GlobalTensor<DTYPE_Z> zGm;
    uint32_t coreIdx;         // 本核序号
    uint32_t beginTile;       // 本核起始块号
    uint32_t beginOffset;     // 本核数据起始元素偏移
    uint32_t tileNum;         // 本核需处理的块数
    uint32_t myLastTileLength; // 本核最后一个 tile 的元素个数
};

extern "C" __global__ __aicore__ void add_custom(
    __gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z, __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
    AscendC::InitSocState();

    REGISTER_TILING_DEFAULT(AddCustomTilingData);  // 注册 TilingData 结构体类型
    GET_TILING_DATA(tilingData, tiling);           // 反序列化 tiling 参数为结构体实例

    KernelAdd<ADD_CUSTOM_TILE_LENGTH> op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.totalBlockNum, tilingData.localBlockNum);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}

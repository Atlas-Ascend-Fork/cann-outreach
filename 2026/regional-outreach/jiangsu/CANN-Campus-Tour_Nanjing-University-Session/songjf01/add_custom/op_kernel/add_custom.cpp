// =============================================================================
// add_custom 算子 Kernel 侧实现 (Ascend C)
//
// 功能: z = x + y (逐元素加法)，x/y/z 均为 2D fp16 ND 张量。
//
// 实现思路:
//   1. Host Tiling 下发总元素个数 totalLength 与 AICore 并发数
//      (SetSimdNumBlocks)，每个 AICore 按 [start, end) 精确切分一段数据，
//      数据量不能被核数整除时尾部自然并入最后一个核，无遗漏、无重叠;
//   2. 每核内部以 TILE_LENGTH 个元素为粒度循环搬运计算，
//      最后一块 (tail) 长度可能小于 TILE_LENGTH，直接按实际长度处理;
//   3. 通过 SetFlag/WaitFlag 管理 MTE2 (GM->UB)、Vector、MTE3 (UB->GM)
//      三条流水线之间的同步，保证数据搬运与计算的正确顺序。
//
// 数据流: GM --MTE2--> UB --Vector(Add)--> UB --MTE3--> GM
// =============================================================================
#include "kernel_operator.h"
#include "../op_host/add_custom_tiling.h"

namespace {
constexpr uint32_t TILE_LENGTH = 1024;  // 每块搬运/计算元素个数 (1024 x 2B = 2KB)
}  // namespace

class AddCustomKernel {
public:
    __aicore__ inline AddCustomKernel() {}

    __aicore__ inline void Init(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z, uint64_t totalLength)
    {
        const uint32_t blockNum = AscendC::GetBlockNum();
        const uint32_t blockIdx = AscendC::GetBlockIdx();
        // 按核精确切分: 第 blockIdx 个核负责 [blockStart, blockEnd) 区间
        const uint64_t blockStart = (totalLength * blockIdx) / blockNum;
        const uint64_t blockEnd = (totalLength * (blockIdx + 1)) / blockNum;
        this->blockLength = blockEnd - blockStart;

        // GlobalTensor 指向本核负责的数据区间
        this->xGm.SetGlobalBuffer((__gm__ half_t *)x + blockStart, this->blockLength);
        this->yGm.SetGlobalBuffer((__gm__ half_t *)y + blockStart, this->blockLength);
        this->zGm.SetGlobalBuffer((__gm__ half_t *)z + blockStart, this->blockLength);
    }

    __aicore__ inline void Process()
    {
        // 小 shape 下部分核可能分不到数据，直接返回
        if (this->blockLength == 0) {
            return;
        }

        // 分配 UB 内存 (单缓冲: 搬运-计算-回写串行执行，逻辑最简且对任意 shape 正确)
        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
        AscendC::LocalTensor<half_t> xLocal = ubAllocator.Alloc<half_t, TILE_LENGTH>();
        AscendC::LocalTensor<half_t> yLocal = ubAllocator.Alloc<half_t, TILE_LENGTH>();
        AscendC::LocalTensor<half_t> zLocal = ubAllocator.Alloc<half_t, TILE_LENGTH>();

        // 预置事件: 保证首轮搬运与首轮计算可以启动
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

        uint64_t offset = 0;
        while (offset < this->blockLength) {
            // 本块实际长度 (tail 块可能小于 TILE_LENGTH)
            const uint32_t curLen =
                (this->blockLength - offset > TILE_LENGTH)
                    ? TILE_LENGTH
                    : static_cast<uint32_t>(this->blockLength - offset);

            // 1. 等 Vector 读完上一轮缓冲后，MTE2 将 x/y 从 GM 搬到 UB
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(xLocal, xGm[static_cast<int32_t>(offset)], curLen);
            AscendC::DataCopy(yLocal, yGm[static_cast<int32_t>(offset)], curLen);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            // 2. 等 MTE3 读完上一轮 zLocal 后，Vector 执行加法 z = x + y
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::Add(zLocal, xLocal, yLocal, curLen);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

            // 3. MTE3 将计算结果从 UB 回写到 GM
            AscendC::DataCopy(zGm[static_cast<int32_t>(offset)], zLocal, curLen);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

            offset += curLen;
        }

        // 等待全部搬运与计算任务结束
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }

private:
    AscendC::GlobalTensor<half_t> xGm;
    AscendC::GlobalTensor<half_t> yGm;
    AscendC::GlobalTensor<half_t> zGm;
    uint64_t blockLength;
};

extern "C" __global__ __aicore__ void add_custom(
    __gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z, __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
    AscendC::InitSocState();

    REGISTER_TILING_DEFAULT(AddCustomTilingData);  // 注册 TilingData 结构体类型
    GET_TILING_DATA(tilingData, tiling);           // 反序列化 tiling 参数为结构体实例

    AddCustomKernel op;
    op.Init(x, y, z, tilingData.totalLength);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}

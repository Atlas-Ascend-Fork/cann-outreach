/**
 * @file add_custom.cpp
 *
 * AddCustom 算子 Kernel 侧实现（Ascend C）。
 *
 * 算子：z = x + y（逐元素相加）。
 * 输入 x / y：2 维 [N2, N1]，float16，ND；
 * 输出 z：与 x 同 shape / dtype / format。
 *
 * 实现流程：CopyIn -> Compute -> CopyOut 三级流水
 *   - CopyIn : MTE2 将本核 x / y 数据从 Global Memory 搬运到 Local Memory
 *   - Compute: VEC 单元执行逐元素加法
 *   - CopyOut: MTE3 将计算结果从 Local Memory 写回 Global Memory
 *
 * 数据规模约束：与 op_host/add_custom.cpp 中配置的
 * NUM_BLOCKS、TILE_NUM 及本文件 BUFFER_NUM、STATIC_TILE_LENGTH 配套，
 * 输入总元素个数需等于 8 * 8 * 2 * 128 = 16384。
 */

#include "kernel_operator.h"
#include "../op_host/add_custom_tiling.h"

constexpr int32_t BUFFER_NUM = 2;              // 每个队列的缓冲区数量（双缓冲）
constexpr uint32_t STATIC_TILE_LENGTH = 128;   // 单个分块长度（元素个数）

template <uint32_t tileLength>
class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    __aicore__ inline void Init(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z,
                                uint32_t totalLength, uint32_t tileNum)
    {
        ascendc_assert(tileNum != 0, "tileNum can not be zero.\n");
        // 每个核上的计算量：总数据量 / 参与计算的核数
        this->blockLength = totalLength / AscendC::GetBlockNum();
        this->tileNum = tileNum;
        // 单个分块长度：每核计算量 / 分块数量 / 双缓冲数量
        uint32_t runtimeTileLength = this->blockLength / tileNum / BUFFER_NUM;
        ascendc_assert(runtimeTileLength == tileLength,
                       "runtime tileLength must match template tileLength.\n");

        // 设置本核的 Global Memory 地址（跳过其他核负责的数据）
        xGm.SetGlobalBuffer((__gm__ DTYPE_X *)x + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y *)y + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        zGm.SetGlobalBuffer((__gm__ DTYPE_Z *)z + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
    }

    __aicore__ inline void Process()
    {
        int32_t loopCount = this->tileNum * BUFFER_NUM;

        // 申请 Local Memory
        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
        AscendC::LocalTensor<DTYPE_X> xLocal = ubAllocator.Alloc<DTYPE_X, tileLength>();
        AscendC::LocalTensor<DTYPE_Y> yLocal = ubAllocator.Alloc<DTYPE_Y, tileLength>();
        AscendC::LocalTensor<DTYPE_Z> zLocal = ubAllocator.Alloc<DTYPE_Z, tileLength>();

        // 初始化流水标志：开始前将 MTE2->VEC、MTE3->VEC 的等待标志置为"就绪"
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

        for (int32_t i = 0; i < loopCount; i++) {
            // ---- CopyIn：等待 VEC 消费完毕，MTE2 搬运本分块的 x / y ----
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);

            AscendC::DataCopy(xLocal, xGm[i * tileLength], tileLength);
            AscendC::DataCopy(yLocal, yGm[i * tileLength], tileLength);

            // 通知 VEC 数据已就绪，并等待 MTE2 搬运完成
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            // ---- Compute：等待 MTE3 读取完毕，VEC 执行逐元素加法 ----
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

            AscendC::Add(zLocal, xLocal, yLocal, tileLength);

            // 通知 MTE2 输入已消费、MTE3 输出已就绪，并等待 MTE3 读取完毕
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

            // ---- CopyOut：MTE3 将本分块计算结果写回 Global Memory ----
            AscendC::DataCopy(zGm[i * tileLength], zLocal, tileLength);

            // 通知 VEC 输出已读取完毕
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }

        // 收尾：等待最后一次搬运完成
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }

private:
    AscendC::GlobalTensor<DTYPE_X> xGm;
    AscendC::GlobalTensor<DTYPE_Y> yGm;
    AscendC::GlobalTensor<DTYPE_Z> zGm;
    uint32_t blockLength;
    uint32_t tileNum;
};

extern "C" __global__ __aicore__ void add_custom(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z,
                                                 __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
    (void)workspace;
    AscendC::InitSocState();

    REGISTER_TILING_DEFAULT(AddCustomTilingData);  // 注册 TilingData 结构体类型
    GET_TILING_DATA(tilingData, tiling);           // 反序列化 tiling 参数为结构体实例

    KernelAdd<STATIC_TILE_LENGTH> op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}

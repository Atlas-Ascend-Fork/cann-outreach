/**
 * @file add_custom.cpp
 * @brief add_custom 算子核函数实现（Ascend C）
 *
 * 功能：对两个 float16 输入张量 x、y 逐元素相加，得到输出张量 z，即 z = x + y。
 * 输入/输出均为 2 维 ND 格式张量，形状相同。
 *
 * 流水说明：采用 MTE2（GM->UB 搬入）/ Vector（计算）/ MTE3（UB->GM 搬出）
 * 三流水，通过 SetFlag/WaitFlag 事件流实现双缓冲流水同步。
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

// 双缓冲个数
constexpr int32_t BUFFER_NUM = 2;
// 编译期分块长度（元素数）
constexpr uint32_t STATIC_TILE_LENGTH = 128;

template <uint32_t tileLength>
class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    /**
     * @brief 初始化：按 Core 均分数据，设置各 Core 的 GM 地址
     */
    __aicore__ inline void Init(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z, uint32_t totalLength,
                                uint32_t tileNum)
    {
        ascendc_assert(tileNum != 0, "tileNum can not be zero.\n");
        // 每个 Core 负责的数据量 = 总数据量 / Core 数
        this->blockLength = totalLength / AscendC::GetBlockNum();
        this->tileNum = tileNum;
        uint32_t runtimeTileLength = this->blockLength / tileNum / BUFFER_NUM;
        ascendc_assert(runtimeTileLength == tileLength, "runtime tileLength must match template tileLength.\n");

        // 设置本 Core 的输入/输出 GM 地址与长度（各 Core 均分）
        xGm.SetGlobalBuffer((__gm__ DTYPE_X *)x + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y *)y + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        zGm.SetGlobalBuffer((__gm__ DTYPE_Z *)z + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
    }

    /**
     * @brief 核心计算逻辑：搬入 -> 计算 z = x + y -> 搬出
     */
    __aicore__ inline void Process()
    {
        int32_t loopCount = this->tileNum * BUFFER_NUM;

        // 申请 UB LocalTensor
        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
        AscendC::LocalTensor<DTYPE_X> xLocal = ubAllocator.Alloc<DTYPE_X, tileLength>();
        AscendC::LocalTensor<DTYPE_Y> yLocal = ubAllocator.Alloc<DTYPE_Y, tileLength>();
        AscendC::LocalTensor<DTYPE_Z> zLocal = ubAllocator.Alloc<DTYPE_Z, tileLength>();

        // 事件流初始化
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

        for (int32_t i = 0; i < loopCount; i++) {
            // 等 Vector 完成上一轮计算，xLocal/yLocal 可安全覆写
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);

            // MTE2：GM -> UB 搬入 x、y
            AscendC::DataCopy(xLocal, xGm[i * tileLength], tileLength);
            AscendC::DataCopy(yLocal, yGm[i * tileLength], tileLength);

            // 等 x、y 搬运完成
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            // 等 MTE3 完成上一轮 z 的写出，zLocal 可安全覆写
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

            // Vector：z = x + y
            AscendC::Add(zLocal, xLocal, yLocal, tileLength);

            // 通知 MTE3 可开始写出 z
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

            // MTE3：UB -> GM 写出 z
            AscendC::DataCopy(zGm[i * tileLength], zLocal, tileLength);

            // 通知下一轮 MTE3 已完成
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }

        // 等待所有流水任务完成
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

/**
 * @brief 算子核函数入口
 *
 * @param x  输入张量 x（float16，ND）
 * @param y  输入张量 y（float16，ND）
 * @param z  输出张量 z（float16，ND）
 * @param workspace  工作区（本算子不使用）
 * @param tiling  Tiling 数据
 */
extern "C" __global__ __aicore__ void add_custom(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z,
                                                 __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
    // 初始化 SoC 配置信息
    AscendC::InitSocState();

    // 注册 TilingData 类型，并反序列化为结构体实例
    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);

    KernelAdd<STATIC_TILE_LENGTH> op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}

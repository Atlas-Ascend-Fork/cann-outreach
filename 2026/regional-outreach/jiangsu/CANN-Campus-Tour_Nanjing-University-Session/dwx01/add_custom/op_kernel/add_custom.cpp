/**
 * @file    add_custom.cpp
 * @brief   add_custom 算子 Kernel 侧实现（Ascend C 编程语言）
 *
 * 计算功能：z = x + y（逐元素加法），float16，ND 格式。
 *
 * 流水设计：
 *   GM -> UB 搬运（MTE2） 与  UB -> GM 写回（MTE3） 相对 矢量计算（VEC）双缓冲流水，
 *   通过 SetFlag / WaitFlag 事件同步保证各单元时序正确。
 *   每次循环处理 STATIC_TILE_LENGTH（128）个元素。
 *
 * 与 Host 侧 Tiling 的配套关系：
 *   totalLength = NUM_BLOCKS * (tileNum * BUFFER_NUM * STATIC_TILE_LENGTH)
 *               = 8 * (8 * 2 * 128) = 16384
 */
#include "kernel_operator.h"
#include "../op_host/add_custom_tiling.h"

// 双缓冲数量
constexpr int32_t BUFFER_NUM = 2;
// 编译期分块长度：每次循环处理的元素个数
constexpr uint32_t STATIC_TILE_LENGTH = 128;

template <uint32_t tileLength>
class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    // 根据 Tiling 参数初始化每个 Core 的 GM Tensor 视图
    __aicore__ inline void Init(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z, uint32_t totalLength,
                                uint32_t tileNum)
    {
        ascendc_assert(tileNum != 0, "tileNum can not be zero.\n");
        // 每个 Core 负责的数据量
        this->blockLength = totalLength / AscendC::GetBlockNum();
        this->tileNum = tileNum;
        // 校验 Host 侧 Tiling 与本文件的分块配置是否配套
        uint32_t runtimeTileLength = this->blockLength / tileNum / BUFFER_NUM;
        ascendc_assert(runtimeTileLength == tileLength, "runtime tileLength must match template tileLength.\n");

        // 当前 Core 的数据区间：起始偏移 = Core 序号 * 每核数据量
        xGm.SetGlobalBuffer((__gm__ DTYPE_X *)(x) + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y *)(y) + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        zGm.SetGlobalBuffer((__gm__ DTYPE_Z *)(z) + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
    }

    // 主计算循环：搬运 / 计算 / 写回 双缓冲流水
    __aicore__ inline void Process()
    {
        int32_t loopCount = this->tileNum * BUFFER_NUM;

        // 分配 UB 本地内存（x、y、z 各一块，模板参数指定大小）
        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
        AscendC::LocalTensor<DTYPE_X> xLocal = ubAllocator.Alloc<DTYPE_X, tileLength>();
        AscendC::LocalTensor<DTYPE_Y> yLocal = ubAllocator.Alloc<DTYPE_Y, tileLength>();
        AscendC::LocalTensor<DTYPE_Z> zLocal = ubAllocator.Alloc<DTYPE_Z, tileLength>();

        // 初始化事件标志：允许首轮数据搬运，且首轮无写回等待
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

        for (int32_t i = 0; i < loopCount; i++) {
            // 等待矢量侧消费完上一轮数据后，搬运新一轮 x、y 到 UB
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(xLocal, xGm[i * tileLength], tileLength);
            AscendC::DataCopy(yLocal, yGm[i * tileLength], tileLength);

            // 数据就绪，通知矢量侧开始计算
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            // 等待上一轮写回完成（MTE3 已消费 zLocal）
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

            // 矢量计算：z = x + y
            AscendC::Add(zLocal, xLocal, yLocal, tileLength);

            // 计算完成，释放 x/y 缓冲；等待矢量侧完成后启动写回
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(zGm[i * tileLength], zLocal, tileLength);

            // 写回完成，通知矢量侧可复用 zLocal
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }

        // 等待最后一轮搬运与写回完成
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }

private:
    AscendC::GlobalTensor<DTYPE_X> xGm;  // 输入 x 的 GM Tensor
    AscendC::GlobalTensor<DTYPE_Y> yGm;  // 输入 y 的 GM Tensor
    AscendC::GlobalTensor<DTYPE_Z> zGm;  // 输出 z 的 GM Tensor
    uint32_t blockLength;                // 每个 AI Core 负责的元素个数
    uint32_t tileNum;                    // 每个 Core 的数据分块数量
};

// 核函数入口（名称必须与算子类型 AddCustom 的下划线命名一致：add_custom）
extern "C" __global__ __aicore__ void add_custom(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z,
                                                 __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
    AscendC::InitSocState();

    // 注册 Tiling 数据类型，并反序列化 Host 侧传入的 Tiling 参数
    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);

    KernelAdd<STATIC_TILE_LENGTH> op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}

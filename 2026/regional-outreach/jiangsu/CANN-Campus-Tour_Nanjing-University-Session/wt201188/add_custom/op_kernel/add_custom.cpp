/**
 * @file add_custom.cpp
 * @brief AddCustom 算子 Kernel 侧实现：z = x + y 逐元素加法
 *
 * 采用 MTE2 搬入 -> Vector 计算 -> MTE3 回写的三级流水，双缓冲提升搬运/计算的并行度。
 * Tiling 数据结构定义位于 op_host/add_custom_tiling.h（Host 与 Kernel 共享）。
 */

#include "kernel_operator.h"

#include "../op_host/add_custom_tiling.h"

// 双缓冲分块数量
constexpr int32_t BUFFER_NUM = 2;
// 静态分块长度（元素个数），需与 Host 侧 Tiling 参数配套：
// totalLength / GetBlockNum() / TILE_NUM / BUFFER_NUM 必须等于该值
constexpr uint32_t STATIC_TILE_LENGTH = 128;

template <uint32_t tileLength>
class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    /**
     * @brief 初始化：计算每个核的数据范围，绑定 GM 地址
     */
    __aicore__ inline void Init(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z, uint32_t totalLength,
                                uint32_t tileNum)
    {
        ascendc_assert(tileNum != 0, "tileNum can not be zero.\n");
        this->blockLength = totalLength / AscendC::GetBlockNum();
        this->tileNum = tileNum;
        // 运行时实际分块长度必须与模板参数一致
        uint32_t runtimeTileLength = this->blockLength / tileNum / BUFFER_NUM;
        ascendc_assert(runtimeTileLength == tileLength,
                       "runtime tileLength must match template tileLength.\n");

        // 按核索引切分每个核负责的 GM 数据段
        xGm.SetGlobalBuffer((__gm__ DTYPE_X *)x + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y *)y + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        zGm.SetGlobalBuffer((__gm__ DTYPE_Z *)z + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
    }

    /**
     * @brief 核心处理：搬运/计算/回写流水循环
     */
    __aicore__ inline void Process()
    {
        int32_t loopCount = this->tileNum * BUFFER_NUM;

        // 分配 UB 本地张量（每个输入/输出各一个本地缓冲，靠事件同步实现流水）
        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
        AscendC::LocalTensor<DTYPE_X> xLocal = ubAllocator.Alloc<DTYPE_X, tileLength>();
        AscendC::LocalTensor<DTYPE_Y> yLocal = ubAllocator.Alloc<DTYPE_Y, tileLength>();
        AscendC::LocalTensor<DTYPE_Z> zLocal = ubAllocator.Alloc<DTYPE_Z, tileLength>();

        // 初始化事件标志，允许首轮搬入/搬出
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

        for (int32_t i = 0; i < loopCount; i++) {
            // 等待上一轮 Vector 计算完成，x/y 本地缓冲可复用
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);

            // MTE2 搬入：x、y 当前分块 GM -> UB
            AscendC::DataCopy(xLocal, xGm[i * tileLength], tileLength);
            AscendC::DataCopy(yLocal, yGm[i * tileLength], tileLength);

            // 通知 Vector 输入数据已就绪；等待上一轮 MTE3 回写完成，z 本地缓冲可复用
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

            // Vector 计算：z = x + y
            AscendC::Add(zLocal, xLocal, yLocal, tileLength);

            // 通知 MTE2/MTE3 本地缓冲可复用/回写，并等待 Vector 计算完成
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

            // MTE3 回写：z 当前分块 UB -> GM
            AscendC::DataCopy(zGm[i * tileLength], zLocal, tileLength);

            // 通知 Vector 回写完成，z 本地缓冲可复用
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }

        // 等待所有搬运/计算事件完成
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }

private:
    // 输入输出 GM 内存地址管理对象
    AscendC::GlobalTensor<DTYPE_X> xGm;
    AscendC::GlobalTensor<DTYPE_Y> yGm;
    AscendC::GlobalTensor<DTYPE_Z> zGm;
    // 每个核上总计算数据大小
    uint32_t blockLength;
    // 每个核上数据分块个数
    uint32_t tileNum;
};

/**
 * @brief 核函数入口
 *
 * 参数顺序固定为：输入、输出、workspace、tiling，不可调整。
 */
extern "C" __global__ __aicore__ void add_custom(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z,
                                                 __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
    // 动态编译场景下初始化 SoC 状态（如缓存配置）
    AscendC::InitSocState();

    // 注册默认 TilingData 结构体类型
    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    // 反序列化 Host 侧传入的 Tiling 参数
    GET_TILING_DATA(tilingData, tiling);

    // 初始化并执行算子
    KernelAdd<STATIC_TILE_LENGTH> op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();

    // 全局同步屏障
    AscendC::PipeBarrier<PIPE_ALL>();
}

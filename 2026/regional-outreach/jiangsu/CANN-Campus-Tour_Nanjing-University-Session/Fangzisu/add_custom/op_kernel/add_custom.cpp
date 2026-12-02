// =============================================================================
// add_custom 算子 - Kernel 侧（Ascend C）实现
//
// 功能：对两个同形状 float16 输入张量 x、y 执行逐元素加法，得到输出 z = x + y。
//
// 编程范式：矢量计算 + 多核并行 + 双缓冲流水。
//   1. 多核并行：数据均分到 NUM_BLOCKS 个 AI Core，每个核处理
//      blockLength = totalLength / GetBlockNum() 个元素；
//   2. Tiling：每个核的数据再切成 TILE_NUM * BUFFER_NUM 块，每块
//      STATIC_TILE_LENGTH 个元素，借助双缓冲实现搬入/计算/搬出流水；
//   3. 每一块：DataCopy(GM->UB) -> Add -> DataCopy(UB->GM)。
//
// 约束：Host 侧 Tiling 与 Kernel 侧常量需配套，
//   totalLength / GetBlockNum() / tileNum / BUFFER_NUM == STATIC_TILE_LENGTH
// （默认 NUM_BLOCKS=8、TILE_NUM=8、BUFFER_NUM=2、STATIC_TILE_LENGTH=128，
//   对应 totalLength=16384，如 [8, 2048]）。
// =============================================================================
#include "kernel_operator.h"

// 与 Host 侧共享的 Tiling 结构（定义于 op_host/ 目录）。
#include "../op_host/add_custom_tiling.h"

constexpr int32_t BUFFER_NUM = 2;             // 双缓冲深度
constexpr uint32_t STATIC_TILE_LENGTH = 128;  // 编译期分块长度（元素数）

template <uint32_t tileLength>
class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    // 初始化：计算当前核的数据分片，并设置 GlobalTensor 地址。
    __aicore__ inline void Init(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z,
                                uint32_t totalLength, uint32_t tileNum)
    {
        ascendc_assert(tileNum != 0, "tileNum can not be zero.\n");
        // 每个核处理的数据长度。
        this->blockLength = totalLength / AscendC::GetBlockNum();
        this->tileNum = tileNum;
        // 运行时分块长度必须与模板参数 STATIC_TILE_LENGTH 一致。
        uint32_t runtimeTileLength = this->blockLength / tileNum / BUFFER_NUM;
        ascendc_assert(runtimeTileLength == tileLength,
                       "runtime tileLength must match template tileLength.\n");

        // 设置当前核的 Global Memory 起始地址（多核数据切分）。
        xGm.SetGlobalBuffer((__gm__ half *)x + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        zGm.SetGlobalBuffer((__gm__ half *)z + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
    }

    // 核心处理：双缓冲流水的 搬入 / 计算 / 搬出。
    __aicore__ inline void Process()
    {
        int32_t loopCount = this->tileNum * BUFFER_NUM;

        // 为 x / y / z 分配片上 Local Memory（UB）。
        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
        AscendC::LocalTensor<half> xLocal = ubAllocator.Alloc<half, tileLength>();
        AscendC::LocalTensor<half> yLocal = ubAllocator.Alloc<half, tileLength>();
        AscendC::LocalTensor<half> zLocal = ubAllocator.Alloc<half, tileLength>();

        // 初始化流水同步标志。
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

        for (int32_t i = 0; i < loopCount; i++) {
            // ---- 搬入：Global Memory -> UB ----
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(xLocal, xGm[i * tileLength], tileLength);
            AscendC::DataCopy(yLocal, yGm[i * tileLength], tileLength);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            // ---- 计算：z = x + y ----
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::Add(zLocal, xLocal, yLocal, tileLength);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

            // ---- 搬出：UB -> Global Memory ----
            AscendC::DataCopy(zGm[i * tileLength], zLocal, tileLength);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }

private:
    AscendC::GlobalTensor<half> xGm;  // 输入 x 的 Global Memory
    AscendC::GlobalTensor<half> yGm;  // 输入 y 的 Global Memory
    AscendC::GlobalTensor<half> zGm;  // 输出 z 的 Global Memory
    uint32_t blockLength;                // 每个核处理的数据长度
    uint32_t tileNum;                    // 每个核的数据切块数
};

// Kernel 入口函数。
// 参数顺序遵循框架约定：输入、输出、workspace、tiling（不要调整顺序）。
extern "C" __global__ __aicore__ void add_custom(__gm__ uint8_t *x, __gm__ uint8_t *y,
                                                 __gm__ uint8_t *z, __gm__ uint8_t *workspace,
                                                 __gm__ uint8_t *tiling)
{
    AscendC::InitSocState();

    // 注册默认 TilingData 结构体类型。
    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    // 将入口 tiling 参数反序列化为结构体实例。
    GET_TILING_DATA(tilingData, tiling);

    KernelAdd<STATIC_TILE_LENGTH> op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}

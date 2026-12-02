/**
 * @file add_custom.cpp
 * @brief add_custom 算子核函数（Kernel）侧实现（Ascend C）
 *
 * 数学公式：z = x + y（逐元素加法）
 * 输入 x、y 与输出 z 均为 float16、2 维 [N2, N1]、ND 格式（内存连续）。
 *
 * 实现要点：
 *   - 按 AI Core 切分：每个 AI Core 处理 totalLength / GetBlockNum() 个元素；
 *   - 每个 AI Core 内部再按 tileNum * BUFFER_NUM 个分块做双缓冲流水；
 *   - 搬运（MTE2 取数 / MTE3 存数）与计算（Vector Add）之间通过
 *     SetFlag / WaitFlag 事件做软硬件流水同步。
 *
 * 数据规模约束（与 Host 侧 Tiling 配套）：
 *   totalLength / GetBlockNum() / tileNum / BUFFER_NUM == STATIC_TILE_LENGTH
 *   默认 NUM_BLOCKS=8, TILE_NUM=8, BUFFER_NUM=2, STATIC_TILE_LENGTH=128，
 *   因此 totalLength（= N2 * N1）需等于 16384，例如 shape = [8, 2048]。
 */
#include "kernel_operator.h"
#include "../op_host/add_custom_tiling.h"

namespace {
constexpr int32_t BUFFER_NUM = 2;              // 双缓冲数量
constexpr uint32_t STATIC_TILE_LENGTH = 128;   // 编译期分块长度（元素个数）
}  // namespace

// 逐元素加法核函数实现类
template <uint32_t tileLength>
class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    // 初始化：按 AI Core 切分全局内存，确定各 buffer 的起始地址与长度
    __aicore__ inline void Init(
        __gm__ uint8_t* x, __gm__ uint8_t* y, __gm__ uint8_t* z,
        uint32_t totalLength, uint32_t tileNum)
    {
        ascendc_assert(tileNum != 0, "tileNum can not be zero.\n");

        // 每个 AI Core 负责处理的数据量
        this->blockLength = totalLength / AscendC::GetBlockNum();
        this->tileNum = tileNum;

        // 运行时实际分块长度，需与模板参数 STATIC_TILE_LENGTH 一致
        uint32_t runtimeTileLength = this->blockLength / tileNum / BUFFER_NUM;
        ascendc_assert(runtimeTileLength == tileLength,
                       "runtime tileLength must match template tileLength.\n");

        // 当前 AI Core 处理的全局内存区间（按 GetBlockIdx() 切分）
        xGm.SetGlobalBuffer((__gm__ DTYPE_X*)x + this->blockLength * AscendC::GetBlockIdx(),
                            this->blockLength);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y*)y + this->blockLength * AscendC::GetBlockIdx(),
                            this->blockLength);
        zGm.SetGlobalBuffer((__gm__ DTYPE_Z*)z + this->blockLength * AscendC::GetBlockIdx(),
                            this->blockLength);
    }

    // 主计算流程：双缓冲流水完成 搬运 -> 计算 -> 搬运
    __aicore__ inline void Process()
    {
        int32_t loopCount = this->tileNum * BUFFER_NUM;

        // 在 UB（Unified Buffer）上分配 x / y / z 的本地张量
        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
        AscendC::LocalTensor<DTYPE_X> xLocal = ubAllocator.Alloc<DTYPE_X, tileLength>();
        AscendC::LocalTensor<DTYPE_Y> yLocal = ubAllocator.Alloc<DTYPE_Y, tileLength>();
        AscendC::LocalTensor<DTYPE_Z> zLocal = ubAllocator.Alloc<DTYPE_Z, tileLength>();

        // 初始化事件 flag（先置位，避免首个 WaitFlag 死等）
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

        for (int32_t i = 0; i < loopCount; i++) {
            // 1) 等待上一次 CopyOut 完成，随后把 x、y 从 GM 取到 UB
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(xLocal, xGm[i * tileLength], tileLength);
            AscendC::DataCopy(yLocal, yGm[i * tileLength], tileLength);

            // 2) 取数完成后通知 Vector 可计算；并等待本次取数真正完成
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            // 3) 等待上一次 Add 完成，再执行 z = x + y
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::Add(zLocal, xLocal, yLocal, tileLength);

            // 4) 计算完成后通知 MTE3 可写回，并等待本次 Add 完成
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

            // 5) 把结果 z 从 UB 写回 GM
            AscendC::DataCopy(zGm[i * tileLength], zLocal, tileLength);

            // 6) 写回完成后通知 Vector 可复用 zLocal
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }

        // 收尾：等待所有搬运与计算完成
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }

private:
    AscendC::GlobalTensor<DTYPE_X> xGm;
    AscendC::GlobalTensor<DTYPE_Y> yGm;
    AscendC::GlobalTensor<DTYPE_Z> zGm;
    uint32_t blockLength = 0;
    uint32_t tileNum = 0;
};

// 核函数入口：参数顺序为 输入、输出、workspace、tiling
extern "C" __global__ __aicore__ void add_custom(
    __gm__ uint8_t* x, __gm__ uint8_t* y, __gm__ uint8_t* z,
    __gm__ uint8_t* workspace, __gm__ uint8_t* tiling)
{
    // 纯 Vector 计算，无 Cube 依赖
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::InitSocState();

    // 注册默认 TilingData 结构体类型，并反序列化 tiling 参数
    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);

    KernelAdd<STATIC_TILE_LENGTH> op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}

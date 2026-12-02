/**
 * @file add_custom.cpp
 * @brief add_custom 算子核函数（Kernel）侧实现
 *
 * 功能：对两个输入张量 x、y 执行逐元素加法，输出 z = x + y。
 *   - 输入 x、y：2 维张量 [N2, N1]，float16，ND 格式
 *   - 输出 z：与 x 同形状、同数据类型
 *
 * 实现方式：多核切分（totalLength / GetBlockNum() 得到每核数据量），
 * 每核内按 tileNum 分块、BUFFER_NUM 双缓冲，通过 SetFlag/WaitFlag 事件机制
 * 完成 GM->UB 搬运、Vector 计算、UB->GM 写回的流水化执行。
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

constexpr int32_t BUFFER_NUM = 2;          // 双缓冲数
constexpr uint32_t STATIC_TILE_LENGTH = 128; // 编译期分块长度（每块 128 个元素）

template <uint32_t tileLength>
class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    /**
     * 初始化：根据 Tiling 参数计算每核数据量、每个 block 的 GM 数据区间
     * 并初始化 GM 全局缓冲
     */
    __aicore__ inline void Init(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z, uint32_t totalLength,
                                uint32_t tileNum)
    {
        ascendc_assert(tileNum != 0, "tileNum can not be zero.\n");
        this->blockLength = totalLength / AscendC::GetBlockNum();
        this->tileNum = tileNum;
        uint32_t runtimeTileLength = this->blockLength / tileNum / BUFFER_NUM;
        ascendc_assert(runtimeTileLength == tileLength, "runtime tileLength must match template tileLength.\n");

        // 每个核只处理自己负责的 [blockIdx * blockLength, (blockIdx + 1) * blockLength) 区间
        xGm.SetGlobalBuffer((__gm__ DTYPE_X *)x + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y *)y + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        zGm.SetGlobalBuffer((__gm__ DTYPE_Z *)z + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
    }

    /**
     * 核心计算流程：GM->UB 搬运 + 逐元素加法 + UB->GM 写回
     */
    __aicore__ inline void Process()
    {
        int32_t loopCount = this->tileNum * BUFFER_NUM;

        // UB（Local Memory）分配
        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
        AscendC::LocalTensor<DTYPE_X> xLocal = ubAllocator.Alloc<DTYPE_X, tileLength>();
        AscendC::LocalTensor<DTYPE_Y> yLocal = ubAllocator.Alloc<DTYPE_Y, tileLength>();
        AscendC::LocalTensor<DTYPE_Z> zLocal = ubAllocator.Alloc<DTYPE_Z, tileLength>();

        // 预置同步标志，保证第一轮循环的搬运/写回不被阻塞
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

        for (int32_t i = 0; i < loopCount; i++) {
            // 等待 MTE2 搬运队列空闲（前一轮的 GM->UB 搬运完成）
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);

            // GM -> UB：搬运 x、y 当前 tile
            AscendC::DataCopy(xLocal, xGm[i * tileLength], tileLength);
            AscendC::DataCopy(yLocal, yGm[i * tileLength], tileLength);

            // 通知 Vector：MTE2 搬运完成
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            // 等待 MTE3 写回队列空闲（前一轮的 UB->GM 写回完成）
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

            // Vector 计算：z = x + y（逐元素加法）
            AscendC::Add(zLocal, xLocal, yLocal, tileLength);

            // 通知 MTE3：Vector 计算完成，可以开始写回
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

            // UB -> GM：写回结果 z
            AscendC::DataCopy(zGm[i * tileLength], zLocal, tileLength);

            // 通知 Vector：MTE3 写回完成
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }

        // 等待所有搬运和写回完成
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }

private:
    AscendC::GlobalTensor<DTYPE_X> xGm; // 输入 x 的 GM 缓冲
    AscendC::GlobalTensor<DTYPE_Y> yGm; // 输入 y 的 GM 缓冲
    AscendC::GlobalTensor<DTYPE_Z> zGm; // 输出 z 的 GM 缓冲
    uint32_t blockLength;               // 每个核负责的数据量
    uint32_t tileNum;                   // 每个核上的分块数
};

/**
 * 算子核函数（Kernel）入口
 * 参数顺序固定为：输入、输出、workspace、tiling，不可调整
 * DTYPE_X / DTYPE_Y / DTYPE_Z 由构建时根据 Host 侧原型注册的数据类型生成（本算子均为 float16）
 */
extern "C" __global__ __aicore__ void add_custom(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z,
                                                 __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
    AscendC::InitSocState();

    REGISTER_TILING_DEFAULT(AddCustomTilingData); // 注册 TilingData 结构体类型
    GET_TILING_DATA(tilingData, tiling);          // 反序列化 tiling 参数为结构体实例

    KernelAdd<STATIC_TILE_LENGTH> op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}

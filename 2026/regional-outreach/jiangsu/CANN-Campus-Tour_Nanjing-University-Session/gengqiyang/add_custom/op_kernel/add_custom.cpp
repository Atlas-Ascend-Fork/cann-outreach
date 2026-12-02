/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Kernel（核函数）侧实现 —— Ascend C
 *
 * 算子定义：z = x + y（逐元素加法）
 *   - 输入 x、y：float16，ND，2D shape [N2, N1]
 *   - 输出 z  ：float16，ND，2D shape [N2, N1]
 *
 * 实现要点：
 *   1. 多核并行：总数据按 GetBlockNum() 个 AI Core 均分，各核处理
 *      blockLength = totalLength / GetBlockNum() 个元素；
 *   2. 单核内流水：将 blockLength 再切分为 TILE_NUM * BUFFER_NUM 个
 *      tileLength（编译期常量 STATIC_TILE_LENGTH=128）的数据块，
 *      BUFFER_NUM=2 双缓冲，通过 SetFlag/WaitFlag 事件同步
 *      搬运(MTE2/MTE3)与矢量计算(V)流水线；
 *   3. 计算接口：AscendC::Add 矢量加法指令，批量向量化、无标量循环；
 *   4. DTYPE_X / DTYPE_Y / DTYPE_Z 由构建系统依据 Host 原型注册的数据类型
 *      自动生成（本工程注册为 float16/half）。
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

constexpr int32_t BUFFER_NUM = 2;          // 每队列双缓冲数
constexpr uint32_t STATIC_TILE_LENGTH = 128;  // 编译期 tile 长度（元素个数）

template <uint32_t tileLength>
class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    /**
     * @brief 初始化：设置本核负责的 Global Memory 地址区间（多核切分）
     */
    __aicore__ inline void Init(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z,
                                uint32_t totalLength, uint32_t tileNum)
    {
        ascendc_assert(tileNum != 0, "tileNum can not be zero.\n");
        this->blockLength = totalLength / AscendC::GetBlockNum();  // 每核计算的数据长度
        this->tileNum = tileNum;                                   // 每核数据切块个数
        uint32_t runtimeTileLength = this->blockLength / tileNum / BUFFER_NUM;
        ascendc_assert(runtimeTileLength == tileLength,
                       "runtime tileLength must match template tileLength.\n");

        // 以 blockLength * GetBlockIdx() 偏移实现多核数据切分
        xGm.SetGlobalBuffer((__gm__ DTYPE_X *)x + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y *)y + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        zGm.SetGlobalBuffer((__gm__ DTYPE_Z *)z + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
    }

    /**
     * @brief 核心处理：双缓冲流水执行 搬入 -> 计算 -> 搬出
     */
    __aicore__ inline void Process()
    {
        int32_t loopCount = this->tileNum * BUFFER_NUM;  // 双缓冲，循环次数翻倍

        // 一次性申请 UB 本地内存
        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
        AscendC::LocalTensor<DTYPE_X> xLocal = ubAllocator.Alloc<DTYPE_X, tileLength>();
        AscendC::LocalTensor<DTYPE_Y> yLocal = ubAllocator.Alloc<DTYPE_Y, tileLength>();
        AscendC::LocalTensor<DTYPE_Z> zLocal = ubAllocator.Alloc<DTYPE_Z, tileLength>();

        // 初始置位，保证第一轮流水可以正常推进
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

        for (int32_t i = 0; i < loopCount; i++) {
            // ---- CopyIn：MTE2 将 x、y 从 Global Memory 搬入 UB ----
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);

            AscendC::DataCopy(xLocal, xGm[i * tileLength], tileLength);
            AscendC::DataCopy(yLocal, yGm[i * tileLength], tileLength);

            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            // ---- Compute：矢量加法 z = x + y ----
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

            AscendC::Add(zLocal, xLocal, yLocal, tileLength);

            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

            // ---- CopyOut：MTE3 将 z 从 UB 搬出到 Global Memory ----
            AscendC::DataCopy(zGm[i * tileLength], zLocal, tileLength);

            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }

        // 等待全部流水任务完成
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }

private:
    AscendC::GlobalTensor<DTYPE_X> xGm;  // 输入 x 的 GM 张量
    AscendC::GlobalTensor<DTYPE_Y> yGm;  // 输入 y 的 GM 张量
    AscendC::GlobalTensor<DTYPE_Z> zGm;  // 输出 z 的 GM 张量
    uint32_t blockLength;  // 每核计算的数据长度
    uint32_t tileNum;      // 每核数据切块个数
};

/**
 * @brief add_custom 算子核函数入口
 *
 * @param x         输入张量 x 的 Global Memory 地址（float16，ND）
 * @param y         输入张量 y 的 Global Memory 地址（float16，ND）
 * @param z         输出张量 z 的 Global Memory 地址（float16，ND）
 * @param workspace 预留 workspace 地址（本算子不使用）
 * @param tiling    Tiling 数据地址
 */
extern "C" __global__ __aicore__ void add_custom(__gm__ uint8_t *x, __gm__ uint8_t *y,
                                                 __gm__ uint8_t *z, __gm__ uint8_t *workspace,
                                                 __gm__ uint8_t *tiling)
{
    AscendC::InitSocState();

    REGISTER_TILING_DEFAULT(AddCustomTilingData);  // 注册 TilingData 结构体类型
    GET_TILING_DATA(tilingData, tiling);           // 反序列化 tiling 参数为结构体实例

    KernelAdd<STATIC_TILE_LENGTH> op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}

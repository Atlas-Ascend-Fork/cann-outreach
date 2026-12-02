/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Ascend C 核函数（Kernel）实现: z = x + y（逐元素加法）
 *
 * 编程范式（Ascend C 向量编程）:
 *   CopyIn  —— DataCopy 将 GM 上的输入 x、y 搬运至片上 UB（Unified Buffer）
 *   Compute —— AscendC::Add 向量双目指令完成逐元素加法
 *   CopyOut —— DataCopy 将 UB 上的计算结果搬回 GM
 *
 * 数据搬运与计算之间通过 SetFlag / WaitFlag 插入同步事件，实现多级流水:
 *   正向同步: MTE2_V（搬入完成再计算）、V_MTE3（计算完成再搬出）
 *   反向同步: V_MTE2（上次计算完再搬入）、MTE3_V（上次搬出完再计算）
 *
 * 说明:
 *   - DTYPE_X / DTYPE_Y / DTYPE_Z 由构建系统根据 Host 侧原型注册的数据类型生成
 *     （本算子为 float16，即 half）
 *   - STATIC_TILE_LENGTH 必须与 Host 侧 Tiling 保持一致（128 个元素）
 */
#include "kernel_operator.h"

#include "../op_host/add_custom_tiling.h"

/// Kernel 侧双缓冲数量，须与 Host 侧一致
constexpr int32_t BUFFER_NUM = 2;
/// Kernel 单次处理块长度（元素个数），须与 Host 侧一致
constexpr uint32_t STATIC_TILE_LENGTH = 128;

/**
 * @brief add_custom 算子核函数类
 * @tparam tileLength 模板参数，单块处理数据长度（编译期常量，单位: 元素个数）
 */
template <uint32_t tileLength>
class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    /**
     * @brief 初始化: 按核数切分 GM 地址，确定单核数据范围
     * @param x/y/z       输入输出张量 GM 基址
     * @param totalLength 总数据量（元素个数）
     * @param tileNum     单核数据分块数量
     */
    __aicore__ inline void Init(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z,
                                uint32_t totalLength, uint32_t tileNum)
    {
        ascendc_assert(tileNum != 0, "tileNum can not be zero.\n");
        // 每个 AI Core 负责 totalLength / 核数 个连续元素
        this->blockLength = totalLength / AscendC::GetBlockNum();
        this->tileNum = tileNum;
        // 运行时块长必须等于模板块长（由 Host 侧 Tiling 保证）
        uint32_t runtimeTileLength = this->blockLength / tileNum / BUFFER_NUM;
        ascendc_assert(runtimeTileLength == tileLength, "runtime tileLength must match template tileLength.\n");

        // 按核索引切分 GM 地址
        xGm.SetGlobalBuffer((__gm__ DTYPE_X *)x + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y *)y + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        zGm.SetGlobalBuffer((__gm__ DTYPE_Z *)z + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
    }

    /**
     * @brief 核心处理逻辑: CopyIn -> Compute -> CopyOut 流水循环
     */
    __aicore__ inline void Process()
    {
        int32_t loopCount = this->tileNum * BUFFER_NUM;

        // 分配 UB 本地张量（x、y、z 各一块）
        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
        AscendC::LocalTensor<DTYPE_X> xLocal = ubAllocator.Alloc<DTYPE_X, tileLength>();
        AscendC::LocalTensor<DTYPE_Y> yLocal = ubAllocator.Alloc<DTYPE_Y, tileLength>();
        AscendC::LocalTensor<DTYPE_Z> zLocal = ubAllocator.Alloc<DTYPE_Z, tileLength>();

        // 预先设置反向同步事件，使首轮迭代无需等待
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

        for (int32_t i = 0; i < loopCount; i++) {
            // ---- CopyIn: 等待上一轮计算完成（防止覆盖未读 UB 数据），搬入 x、y ----
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(xLocal, xGm[i * tileLength], tileLength);
            AscendC::DataCopy(yLocal, yGm[i * tileLength], tileLength);

            // 正向同步: 通知 Vector 流水数据已搬入，并等待搬入完成
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            // ---- Compute: 等待上一轮搬出完成，执行逐元素加法 z = x + y ----
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::Add(zLocal, xLocal, yLocal, tileLength);

            // 正向同步: 计算完成，允许开始搬出结果
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

            // ---- CopyOut: 结果从 UB 搬回 GM ----
            AscendC::DataCopy(zGm[i * tileLength], zLocal, tileLength);

            // 反向同步: 通知 Vector 流水本轮搬出完成
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }

        // 等待所有未完成的搬运与计算
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }

private:
    AscendC::GlobalTensor<DTYPE_X> xGm;  ///< 输入 x 全局张量（已按核切分）
    AscendC::GlobalTensor<DTYPE_Y> yGm;  ///< 输入 y 全局张量（已按核切分）
    AscendC::GlobalTensor<DTYPE_Z> zGm;  ///< 输出 z 全局张量（已按核切分）
    uint32_t blockLength;                ///< 本核处理元素个数
    uint32_t tileNum;                    ///< 单核数据分块数量
};

/**
 * @brief 核函数入口
 * @param x         输入 x GM 地址（float16, [N2, N1], ND）
 * @param y         输入 y GM 地址（float16, [N2, N1], ND）
 * @param z         输出 z GM 地址（float16, [N2, N1], ND）
 * @param workspace 本算子未使用
 * @param tiling    Tiling 数据 GM 地址
 */
extern "C" __global__ __aicore__ void add_custom(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z,
                                                 __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
    AscendC::InitSocState();

    REGISTER_TILING_DEFAULT(AddCustomTilingData);  // 注册 TilingData 结构体类型
    GET_TILING_DATA(tilingData, tiling);           // 反序列化 tiling 参数为结构体实例

    KernelAdd<STATIC_TILE_LENGTH> op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}

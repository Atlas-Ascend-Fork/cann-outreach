/**
 * @file add_custom.cpp
 * @brief add_custom 算子核函数（Kernel）侧实现（Ascend C）。
 *
 * 算子语义：z = x + y（逐元素加法）
 * 数据类型：float16（设备侧 half）；数据格式：ND；shape：2 维 [N2, N1]。
 *
 * 编程范式：矢量（AIV）数据搬运 + 计算 + 回写 的流水处理，配合双缓冲
 * （BUFFER_NUM = 2）在 GM <-> UB 搬运与 UB 内计算之间重叠，提升吞吐。
 *
 * 数据并行切分（与 Host 侧 TilingFunc 配套）：
 *   - 核间（Block）：整体数据按 GetBlockNum() 个 AICore 均分，
 *     单核处理 blockLength = totalLength / GetBlockNum() 个元素，
 *     起始地址偏移 blockLength * GetBlockIdx()。
 *   - 核内（Tile）：单核数据按 tileNum * BUFFER_NUM 个块循环，
 *     每块 STATIC_TILE_LENGTH 个元素。
 *   约束：totalLength / GetBlockNum() / tileNum / BUFFER_NUM == STATIC_TILE_LENGTH。
 *
 * 入口参数顺序固定为「输入、输出、workspace、tiling」：
 *   add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

namespace {
constexpr int32_t BUFFER_NUM = 2;                 // 双缓冲数量
constexpr uint32_t STATIC_TILE_LENGTH = 128;      // 编译期分块长度（元素个数）
}  // namespace

template <uint32_t tileLength>
class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    /**
     * @brief 初始化：根据 Tiling 参数计算单核处理范围，绑定 GM 地址。
     * @param x        输入 x 的 GM 地址
     * @param y        输入 y 的 GM 地址
     * @param z        输出 z 的 GM 地址
     * @param totalLength 总元素个数
     * @param tileNum  单核数据分块数
     */
    __aicore__ inline void Init(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z,
                                uint32_t totalLength, uint32_t tileNum)
    {
        ascendc_assert(tileNum != 0, "tileNum can not be zero.\n");
        this->blockLength = totalLength / AscendC::GetBlockNum();
        this->tileNum = tileNum;
        uint32_t runtimeTileLength = this->blockLength / tileNum / BUFFER_NUM;
        ascendc_assert(runtimeTileLength == tileLength,
                       "runtime tileLength must match template tileLength.\n");

        // 绑定本核负责的 GM 数据段
        xGm.SetGlobalBuffer((__gm__ DTYPE_X *)x + this->blockLength * AscendC::GetBlockIdx(),
                            this->blockLength);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y *)y + this->blockLength * AscendC::GetBlockIdx(),
                            this->blockLength);
        zGm.SetGlobalBuffer((__gm__ DTYPE_Z *)z + this->blockLength * AscendC::GetBlockIdx(),
                            this->blockLength);
    }

    /**
     * @brief 核心计算：循环执行「搬入 -> 计算 -> 搬出」，完成 z = x + y。
     */
    __aicore__ inline void Process()
    {
        int32_t loopCount = this->tileNum * BUFFER_NUM;

        // 分配 UB 本地缓冲（输入 x、y，输出 z）
        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
        AscendC::LocalTensor<DTYPE_X> xLocal = ubAllocator.Alloc<DTYPE_X, tileLength>();
        AscendC::LocalTensor<DTYPE_Y> yLocal = ubAllocator.Alloc<DTYPE_Y, tileLength>();
        AscendC::LocalTensor<DTYPE_Z> zLocal = ubAllocator.Alloc<DTYPE_Z, tileLength>();

        // 初始化流水同步标志
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

        for (int32_t i = 0; i < loopCount; i++) {
            // ---- 搬入（MTE2: GM -> UB）----
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(xLocal, xGm[i * tileLength], tileLength);
            AscendC::DataCopy(yLocal, yGm[i * tileLength], tileLength);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            // ---- 计算（Vector: z = x + y）----
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::Add(zLocal, xLocal, yLocal, tileLength);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

            // ---- 搬出（MTE3: UB -> GM）----
            AscendC::DataCopy(zGm[i * tileLength], zLocal, tileLength);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }

        // 收尾：等待所有搬运/计算完成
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

/**
 * @brief 核函数入口（由框架调用）。
 * @param x         输入 x
 * @param y         输入 y
 * @param z         输出 z
 * @param workspace 本算子未使用（保留参数）
 * @param tiling    Host 侧传入的 Tiling 数据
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

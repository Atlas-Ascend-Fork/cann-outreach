/**
 * Function : z = x + y （逐元素加法）
 *
 * 本算子为 Ascend C 自定义算子 add_custom：
 *   - 输入 x、y：2 维张量 [N2, N1]，float16，Format = ND，shape 一致
 *   - 输出 z  ：2 维张量 [N2, N1]，float16，Format = ND，shape 与输入一致
 *
 * 数据切分策略（两级切分）：
 *   1. 多核切分：totalLength / GetBlockNum() 个元素分配给每个 AI Core；
 *   2. 核内切块：每个核的数据再按 tileNum 分块，配合 BUFFER_NUM 双缓冲流水。
 *
 * ⚠️ 数据规模约束（Kernel 侧断言保证）：
 *       totalLength / GetBlockNum() / tileNum / BUFFER_NUM == STATIC_TILE_LENGTH
 *   即 totalLength = NUM_BLOCKS * TILE_NUM * BUFFER_NUM * STATIC_TILE_LENGTH
 *                = 8 * 8 * 2 * 128 = 16384（默认参数下）。
 *   调用算子时需按此关系设置数据规模；如需支持其他规模，请同步修改
 *   Host 侧 Tiling 的 NUM_BLOCKS / TILE_NUM 与此处的 BUFFER_NUM /
 *   STATIC_TILE_LENGTH，保持一致。
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

constexpr int32_t BUFFER_NUM = 2;           // 双缓冲数
constexpr uint32_t STATIC_TILE_LENGTH = 128;  // 编译期分块长度（元素个数）

template <uint32_t tileLength>
class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    __aicore__ inline void Init(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z,
                                uint32_t totalLength, uint32_t tileNum)
    {
        ascendc_assert(tileNum != 0, "tileNum can not be zero.\n");
        // 每个 AI Core 负责的数据长度（多核切分）
        this->blockLength = totalLength / AscendC::GetBlockNum();
        this->tileNum = tileNum;
        // 核内实际每个 buffer 处理的元素数，必须与编译期模板参数一致
        uint32_t runtimeTileLength = this->blockLength / tileNum / BUFFER_NUM;
        ascendc_assert(runtimeTileLength == tileLength,
                       "runtime tileLength must match template tileLength.\n");

        // 根据当前核编号偏移，设置本核的输入输出 GlobalTensor 区间
        xGm.SetGlobalBuffer((__gm__ DTYPE_X *)(x) + this->blockLength * AscendC::GetBlockIdx(),
                            this->blockLength);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y *)(y) + this->blockLength * AscendC::GetBlockIdx(),
                            this->blockLength);
        zGm.SetGlobalBuffer((__gm__ DTYPE_Z *)(z) + this->blockLength * AscendC::GetBlockIdx(),
                            this->blockLength);
    }

    __aicore__ inline void Process()
    {
        int32_t loopCount = this->tileNum * BUFFER_NUM;

        // 分配 UB 本地内存：输入 x、y 与输出 z 各一块 tileLength 大小
        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
        AscendC::LocalTensor<DTYPE_X> xLocal = ubAllocator.Alloc<DTYPE_X, tileLength>();
        AscendC::LocalTensor<DTYPE_Y> yLocal = ubAllocator.Alloc<DTYPE_Y, tileLength>();
        AscendC::LocalTensor<DTYPE_Z> zLocal = ubAllocator.Alloc<DTYPE_Z, tileLength>();

        // 初始化同步事件标志
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

        for (int32_t i = 0; i < loopCount; i++) {
            // 等待上一轮输出搬出完成，避免 MTE2 搬入覆盖还在写出的数据
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);

            // GM -> UB：搬入当前块的 x、y
            AscendC::DataCopy(xLocal, xGm[i * tileLength], tileLength);
            AscendC::DataCopy(yLocal, yGm[i * tileLength], tileLength);

            // 标记搬入完成并等待
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            // 等待上一轮输出数据被 MTE3 搬出完毕
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

            // UB 上执行逐元素加法：z = x + y
            AscendC::Add(zLocal, xLocal, yLocal, tileLength);

            // 标记 Vector 计算完成（MTE2 可再次搬入、MTE3 可搬出）
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            // 等待计算结果可被搬出
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

            // UB -> GM：搬出当前块结果
            AscendC::DataCopy(zGm[i * tileLength], zLocal, tileLength);

            // 标记输出搬出完成
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }

        // 等待所有搬运/计算完成
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }

private:
    AscendC::GlobalTensor<DTYPE_X> xGm;
    AscendC::GlobalTensor<DTYPE_Y> yGm;
    AscendC::GlobalTensor<DTYPE_Z> zGm;
    uint32_t blockLength;  // 每个核上总计算数据大小
    uint32_t tileNum;      // 每个核上总计算数据分块个数
};

// 核函数入口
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

/**
 * @file add_custom.cpp
 * @brief AddCustom 算子 Kernel 侧实现。
 *
 * 算子名称：add_custom
 * 功能描述：对两个输入张量 x、y 执行逐元素加法，返回结果张量 z。
 * 数学公式：z = x + y
 * 数据规格：
 * - 数据类型：float16
 * - 数据格式：ND
 * - Shape：2 维，如 [N2, N1]
 *
 * 实现思路：
 * 1. Host 侧 Tiling 根据输入总元素数计算 tileNum；
 * 2. Kernel 侧按 AIV Block 切分数据，每个 Block 负责连续 blockLength 个元素；
 * 3. 使用 MTE2/SIMD/MTE3 流水线完成 GM -> UB -> SIMD Add -> UB -> GM。
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t STATIC_TILE_LENGTH = 128;

template <uint32_t tileLength>
class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    __aicore__ inline void Init(__gm__ uint8_t *x,
                                __gm__ uint8_t *y,
                                __gm__ uint8_t *z,
                                uint32_t totalLength,
                                uint32_t tileNum)
    {
        ascendc_assert(tileNum != 0, "tileNum can not be zero.\n");

        this->tileNum = tileNum;
        this->blockLength = totalLength / AscendC::GetBlockNum();
        uint32_t runtimeTileLength = this->blockLength / tileNum / BUFFER_NUM;
        ascendc_assert(runtimeTileLength == tileLength,
                       "runtime tileLength must match template tileLength.\n");

        xGm.SetGlobalBuffer((__gm__ DTYPE_X *)x + this->blockLength * AscendC::GetBlockIdx(),
                            this->blockLength);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y *)y + this->blockLength * AscendC::GetBlockIdx(),
                            this->blockLength);
        zGm.SetGlobalBuffer((__gm__ DTYPE_Z *)z + this->blockLength * AscendC::GetBlockIdx(),
                            this->blockLength);
    }

    __aicore__ inline void Process()
    {
        int32_t loopCount = this->tileNum * BUFFER_NUM;

        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
        AscendC::LocalTensor<DTYPE_X> xLocal = ubAllocator.Alloc<DTYPE_X, tileLength>();
        AscendC::LocalTensor<DTYPE_Y> yLocal = ubAllocator.Alloc<DTYPE_Y, tileLength>();
        AscendC::LocalTensor<DTYPE_Z> zLocal = ubAllocator.Alloc<DTYPE_Z, tileLength>();

        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

        for (int32_t i = 0; i < loopCount; i++) {
            // 等待 SIMD 上一轮计算完成，释放 xLocal / yLocal
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);

            // MTE2：GM -> UB，搬运 x、y 输入
            AscendC::DataCopy(xLocal, xGm[i * tileLength], tileLength);
            AscendC::DataCopy(yLocal, yGm[i * tileLength], tileLength);

            // 通知 SIMD：输入已就绪
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            // 等待 MTE3 上一轮写回完成，释放 zLocal
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

            // SIMD：执行逐元素加法 z = x + y
            // DTYPE 为 half 时直接执行 float16 加法
            AscendC::Add(zLocal, xLocal, yLocal, tileLength);

            // 通知 MTE3：结果已就绪
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

            // MTE3：UB -> GM，写回结果
            AscendC::DataCopy(zGm[i * tileLength], zLocal, tileLength);

            // 通知 SIMD：zLocal 已释放
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }

        // 等待所有流水完成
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

extern "C" __global__ __aicore__ void add_custom(__gm__ uint8_t *x,
                                                  __gm__ uint8_t *y,
                                                  __gm__ uint8_t *z,
                                                  __gm__ uint8_t *workspace,
                                                  __gm__ uint8_t *tiling)
{
    AscendC::InitSocState();

    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);

    KernelAdd<STATIC_TILE_LENGTH> op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}

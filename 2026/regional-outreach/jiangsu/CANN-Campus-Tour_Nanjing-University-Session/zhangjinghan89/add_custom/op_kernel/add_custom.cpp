/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Kernel 侧实现（Ascend C / AI Core SIMD）
 *
 * 功能：z = x + y，对两个 float16 二维张量 [N2, N1]（ND 格式）执行逐元素加法。
 *
 * 数据划分：由 Host 侧 Tiling（AddCustomTilingData，定义于 op_host/add_custom_tiling.h）
 * 提供，每个 AI Core 负责一段连续元素；Kernel 侧使用 TQue 双缓冲
 * 在 GM 与 UB 之间分块搬运，向量单元执行 Add 计算，实现搬运与计算流水重叠。
 */
#include "kernel_operator.h"
#include "../op_host/add_custom_tiling.h"

constexpr int32_t BUFFER_NUM = 2;       // 双缓冲数量
constexpr uint32_t TILE_LENGTH = 256;   // 每轮搬运/计算元素数（256 * 2B = 512B/块）

template <class dtypeX, class dtypeY, class dtypeZ>
class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    __aicore__ inline void Init(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z,
                                const AddCustomTilingData &tilingData)
    {
        uint32_t coreId = AscendC::GetBlockIdx();

        // 本 AI Core 处理的元素数（前 perBlockRemainder 个核各多处理 1 个）
        this->coreLength = tilingData.perBlock;
        if (coreId < tilingData.perBlockRemainder) {
            this->coreLength += 1;
        }
        // 本 AI Core 负责区间的起始元素偏移
        uint32_t offset = tilingData.perBlock * coreId +
                          (coreId < tilingData.perBlockRemainder ? coreId : tilingData.perBlockRemainder);

        xGm.SetGlobalBuffer((__gm__ dtypeX *)x + offset, this->coreLength);
        yGm.SetGlobalBuffer((__gm__ dtypeY *)y + offset, this->coreLength);
        zGm.SetGlobalBuffer((__gm__ dtypeZ *)z + offset, this->coreLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, TILE_LENGTH * sizeof(dtypeX));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, TILE_LENGTH * sizeof(dtypeY));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, TILE_LENGTH * sizeof(dtypeZ));
    }

    __aicore__ inline void Process()
    {
        if (this->coreLength == 0) {
            return;
        }
        uint32_t tileCount = (this->coreLength + TILE_LENGTH - 1) / TILE_LENGTH;

        CopyIn(0);
        for (uint32_t i = 0; i < tileCount; i++) {
            // 预取下一个 tile，使搬运与当前 tile 的计算重叠
            if (i + 1 < tileCount) {
                CopyIn(i + 1);
            }
            Compute(i);
            CopyOut(i);
        }
    }

private:
    // 第 tileIdx 个 tile 的实际元素数（最后一个 tile 可能不足 TILE_LENGTH）
    __aicore__ inline uint32_t TileLengthAt(uint32_t tileIdx) const
    {
        uint32_t begin = tileIdx * TILE_LENGTH;
        uint32_t remain = this->coreLength - begin;
        return remain < TILE_LENGTH ? remain : TILE_LENGTH;
    }

    // GM -> UB：搬运第 tileIdx 个 tile 的输入数据
    __aicore__ inline void CopyIn(uint32_t tileIdx)
    {
        uint32_t count = TileLengthAt(tileIdx);
        AscendC::LocalTensor<dtypeX> xLocal = inQueueX.AllocTensor<dtypeX>();
        AscendC::LocalTensor<dtypeY> yLocal = inQueueY.AllocTensor<dtypeY>();
        AscendC::DataCopy(xLocal, xGm[tileIdx * TILE_LENGTH], count);
        AscendC::DataCopy(yLocal, yGm[tileIdx * TILE_LENGTH], count);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    // UB 内向量计算：z = x + y
    __aicore__ inline void Compute(uint32_t tileIdx)
    {
        uint32_t count = TileLengthAt(tileIdx);
        AscendC::LocalTensor<dtypeX> xLocal = inQueueX.DeQue<dtypeX>();
        AscendC::LocalTensor<dtypeY> yLocal = inQueueY.DeQue<dtypeY>();
        AscendC::LocalTensor<dtypeZ> zLocal = outQueueZ.AllocTensor<dtypeZ>();
        AscendC::Add(zLocal, xLocal, yLocal, count);
        outQueueZ.EnQue<dtypeZ>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    // UB -> GM：回写第 tileIdx 个 tile 的结果
    __aicore__ inline void CopyOut(uint32_t tileIdx)
    {
        uint32_t count = TileLengthAt(tileIdx);
        AscendC::LocalTensor<dtypeZ> zLocal = outQueueZ.DeQue<dtypeZ>();
        AscendC::DataCopy(zGm[tileIdx * TILE_LENGTH], zLocal, count);
        outQueueZ.FreeTensor(zLocal);
    }

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueX;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueY;
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> outQueueZ;
    AscendC::GlobalTensor<dtypeX> xGm;
    AscendC::GlobalTensor<dtypeY> yGm;
    AscendC::GlobalTensor<dtypeZ> zGm;
    uint32_t coreLength = 0;
};

extern "C" __global__ __aicore__ void add_custom(
    __gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z,
    __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
    AscendC::InitSocState();

    REGISTER_TILING_DEFAULT(AddCustomTilingData);  // 注册 TilingData 结构体类型
    GET_TILING_DATA(tilingData, tiling);           // 反序列化 tiling 参数为结构体实例

    KernelAdd<DTYPE_X, DTYPE_Y, DTYPE_Z> op;
    op.Init(x, y, z, tilingData);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}

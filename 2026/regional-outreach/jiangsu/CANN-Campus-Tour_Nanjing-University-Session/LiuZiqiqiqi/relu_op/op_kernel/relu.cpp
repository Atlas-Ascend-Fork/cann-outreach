/*!
 * \file    relu.cpp
 * \brief   Relu 算子 kernel 侧实现（Ascend C）
 *
 * 算子功能：y = max(0, x)
 * 输入：x，float16，4D ND 格式 [N4, N3, N2, N1]
 * 输出：y，float16，4D ND 格式，与输入同 shape
 *
 * 实现要点：
 *  1. 多核切分：按 tile（2048 个元素 = 4KB）将数据划分到各 AI Core，
 *     tile 边界天然满足 DataCopy 的 32 字节对齐要求；
 *  2. 双缓冲流水线：DataCopy 搬入（CopyIn）→ 计算（Compute）→ 搬出（CopyOut），
 *     搬运与计算在 MTE1/向量计算单元/MTE2 之间流水并行；
 *  3. 计算指令：AscendC::Relu 逐元素计算，half 为精确运算。
 */

#include "kernel_operator.h"

#include "relu_tiling_data.h"

using namespace AscendC;

#define BUFFER_NUM 2    ///< 双缓冲个数
#define TILE_LEN   2048 ///< 每个 tile 的元素数（2048 * sizeof(half) = 4KB）

class KernelRelu {
public:
    __aicore__ inline KernelRelu() {}

    __aicore__ inline void Init(__gm__ uint8_t *x, __gm__ uint8_t *y, uint32_t totalLength, uint32_t tileNum)
    {
        this->totalLength = totalLength;
        this->totalTileNum = tileNum;
        // 本核负责的 tile 区间为 [startTile, startTile + tileNum)
        this->tileNum = (tileNum + GetBlockNum() - 1) / GetBlockNum();
        this->startTile = this->tileNum * GetBlockIdx();

        // 设置 GM 张量（全量，按 tile 偏移访问）
        xGm.SetGlobalBuffer((__gm__ half *)x, totalLength);
        yGm.SetGlobalBuffer((__gm__ half *)y, totalLength);

        // 分配 pipeline 使用的 UB 空间，单位为字节
        pipe.InitBuffer(inQueueX, BUFFER_NUM, TILE_LEN * sizeof(half));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, TILE_LEN * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        for (uint32_t i = 0; i < this->tileNum; ++i) {
            uint32_t tileIdx = this->startTile + i;
            uint32_t offset = tileIdx * TILE_LEN;
            if (offset >= this->totalLength) {
                break;
            }
            // 最后一个 tile 可能不足 TILE_LEN 个元素
            uint32_t remain = this->totalLength - offset;
            uint32_t curLen = (TILE_LEN < remain) ? TILE_LEN : remain;

            CopyIn(offset, curLen);
            Compute(curLen);
            CopyOut(offset, curLen);
        }
    }

private:
    // 搬入：将第 offset 处的 curLen 个元素从 GM 拷贝到 UB
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t curLen)
    {
        auto xLocal = inQueueX.AllocTensor<half>();
        DataCopy(xLocal, xGm[offset], curLen);
        inQueueX.EnQue(xLocal);
    }

    // 计算：dst = max(0, src)
    __aicore__ inline void Compute(uint32_t curLen)
    {
        auto xLocal = inQueueX.DeQue<half>();
        auto yLocal = outQueueY.AllocTensor<half>();
        AscendC::Relu(yLocal, xLocal, curLen);
        inQueueX.FreeTensor(xLocal);
        outQueueY.EnQue(yLocal);
    }

    // 搬出：将计算结果从 UB 写回 GM
    __aicore__ inline void CopyOut(uint32_t offset, uint32_t curLen)
    {
        auto yLocal = outQueueY.DeQue<half>();
        DataCopy(yGm[offset], yLocal, curLen);
        outQueueY.FreeTensor(yLocal);
    }

    TPipe pipe;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueueY;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    uint32_t totalLength;
    uint32_t totalTileNum;
    uint32_t tileNum;
    uint32_t startTile;
};

/*!
 * \brief Relu 算子核函数入口
 * \param [in]  x         输入张量 GM 地址（float16，4D ND）
 * \param [out] y         输出张量 GM 地址（float16，4D ND）
 * \param [in]  workspace 工作内存 GM 地址（本算子未使用）
 * \param [in]  tiling    Tiling 数据 GM 地址（ReluTilingData）
 */
extern "C" __global__ __aicore__ void relu(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *workspace,
                                           __gm__ uint8_t *tiling)
{
    REGISTER_TILING_DEFAULT(ReluTilingData);
    GET_TILING_DATA(tilingData, tiling);
    KernelRelu op;
    op.Init(x, y, tilingData.totalLength, tilingData.tileNum);
    op.Process();
}

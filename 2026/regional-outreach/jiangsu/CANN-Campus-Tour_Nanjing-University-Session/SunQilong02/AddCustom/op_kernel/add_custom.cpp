/**
 * @file    add_custom.cpp
 * @brief   AddCustom 算子 AI Core 侧 kernel 实现
 *
 * 算子定义：
 *   - 名称：add_custom
 *   - 功能：z = x + y（逐元素加法）
 *   - Shape：2 维 [N2, N1]
 *   - 数据类型：float16
 *   - 数据格式：ND
 *
 * 实现思路：
 *   1. ND 格式下 2D 张量内存连续，kernel 将其拍平为 totalLength = N2 * N1 的 1D 序列；
 *   2. totalLength 在所有 AI Core 间均分（余数划给最后一个核），每个核再切成
 *      tileNum 个 tile，以 CopyIn -> Compute -> CopyOut 双缓冲流水执行；
 *   3. 最后一个 tile 取本核余数（TileLen），保证任意元素个数不丢失、不越界。
 */

#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

// 双缓冲流水，必须与 host 侧 TilingFunc 中 BUFFER_NUM 保持一致
constexpr int32_t BUFFER_NUM = 2;

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    // 初始化：完成本核数据切分与队列缓冲分配
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength, uint32_t tileNum)
    {
        const uint32_t blockNum = GetBlockNum();
        ASSERT(blockNum != 0 && "block num can not be zero!");
        ASSERT(tileNum != 0 && "tile num can not be zero!");

        // 均分 + 余数划给最后一个核
        const uint32_t baseLen = totalLength / blockNum;
        this->blockIdx = GetBlockIdx();
        this->blockLength = (this->blockIdx == blockNum - 1) ? (totalLength - baseLen * (blockNum - 1)) : baseLen;

        // 本核数据量小于分块数时减少 tile 数，保证 tile 长度不为 0
        if (this->blockLength == 0) {
            this->tileNum = 0;
        } else if (this->blockLength < tileNum) {
            this->tileNum = this->blockLength;
        } else {
            this->tileNum = tileNum;
        }

        this->baseTileLen = (this->tileNum == 0) ? 0 : this->blockLength / this->tileNum;
        // 最后一个 tile 长度至多 baseTileLen + (tileNum - 1)，队列缓冲按上界分配
        this->tileLenMax = this->baseTileLen + this->tileNum;
        if (this->tileLenMax > this->blockLength) {
            this->tileLenMax = this->blockLength;
        }
        if (this->tileLenMax == 0) {
            this->tileLenMax = 1;
        }

        // 当前核的 GM 起始地址
        const uint64_t offsetBytes = (uint64_t)baseLen * this->blockIdx * sizeof(__half);
        xGm.SetGlobalBuffer((__gm__ __half *)(x + offsetBytes), this->blockLength);
        yGm.SetGlobalBuffer((__gm__ __half *)(y + offsetBytes), this->blockLength);
        zGm.SetGlobalBuffer((__gm__ __half *)(z + offsetBytes), this->blockLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLenMax * sizeof(__half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileLenMax * sizeof(__half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileLenMax * sizeof(__half));
    }

    // 核心处理：按 tile 执行 CopyIn -> Compute -> CopyOut 三级流水
    __aicore__ inline void Process()
    {
        for (int32_t i = 0; i < this->tileNum; ++i) {
            const uint32_t len = TileLen(i);
            CopyIn(i, len);
            Compute(len);
            CopyOut(i, len);
        }
    }

private:
    // 第 i 个 tile 的长度，最后一个 tile 取本核余数
    __aicore__ inline uint32_t TileLen(int32_t i) const
    {
        if (i == this->tileNum - 1) {
            return this->blockLength - (uint32_t)i * this->baseTileLen;
        }
        return this->baseTileLen;
    }

    // 搬入：GM -> UB
    __aicore__ inline void CopyIn(int32_t progress, uint32_t len)
    {
        LocalTensor<__half> xLocal = inQueueX.AllocTensor<__half>();
        LocalTensor<__half> yLocal = inQueueY.AllocTensor<__half>();
        DataCopy(xLocal, xGm[(uint32_t)progress * this->baseTileLen], len);
        DataCopy(yLocal, yGm[(uint32_t)progress * this->baseTileLen], len);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    // 计算：z = x + y
    __aicore__ inline void Compute(uint32_t len)
    {
        LocalTensor<__half> xLocal = inQueueX.DeQue<__half>();
        LocalTensor<__half> yLocal = inQueueY.DeQue<__half>();
        LocalTensor<__half> zLocal = outQueueZ.AllocTensor<__half>();
        Add(zLocal, xLocal, yLocal, len);
        outQueueZ.EnQue<__half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    // 搬出：UB -> GM
    __aicore__ inline void CopyOut(int32_t progress, uint32_t len)
    {
        LocalTensor<__half> zLocal = outQueueZ.DeQue<__half>();
        DataCopy(zGm[(uint32_t)progress * this->baseTileLen], zLocal, len);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    GlobalTensor<__half> xGm;
    GlobalTensor<__half> yGm;
    GlobalTensor<__half> zGm;

    uint32_t blockIdx = 0;
    uint32_t blockLength = 0;
    uint32_t tileNum = 0;
    uint32_t baseTileLen = 0;
    uint32_t tileLenMax = 0;
};

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    // 获取 Host 侧传入的 Tiling 参数（参数顺序固定为：输入、输出、workspace、tiling，不要调整）
    GET_TILING_DATA(tilingData, tiling);
    KernelAdd op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    if (TILING_KEY_IS(1)) {
        op.Process();
    }
}

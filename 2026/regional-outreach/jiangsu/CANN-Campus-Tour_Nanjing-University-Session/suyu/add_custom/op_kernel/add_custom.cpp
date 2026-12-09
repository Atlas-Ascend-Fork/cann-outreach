/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Kernel 侧实现（Ascend C，AI Core 向量）
 *
 * z = x + y，逐元素加法
 *   x, y: 输入，2 维 ND [N2, N1]，float16
 *   z:    输出，2 维 ND [N2, N1]，float16
 * ND 格式下数据连续存放，因此按总元素数 totalLength = N2 * N1 直接计算。
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                uint32_t totalLength, uint32_t tileNum)
    {
        ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
        ASSERT(tileNum != 0 && "tile num can not be zero!");
        this->totalLength = totalLength;
        this->tileNum = tileNum;

        xGlobal.SetGlobalBuffer((__gm__ __half *)x);
        yGlobal.SetGlobalBuffer((__gm__ __half *)y);
        zGlobal.SetGlobalBuffer((__gm__ __half *)z);

        // 每个核计算 totalLength / GetBlockNum()（向上取整）个元素，再分为 tileNum 块
        singleCoreSize = (totalLength + GetBlockNum() - 1) / GetBlockNum();
        tileLength = (singleCoreSize + tileNum - 1) / tileNum;

        // 每个队列持有一份分块大小的缓冲
        pipe.InitBuffer(xQueue, 1, tileLength * sizeof(__half));
        pipe.InitBuffer(yQueue, 1, tileLength * sizeof(__half));
        pipe.InitBuffer(zQueue, 1, tileLength * sizeof(__half));
    }

    __aicore__ inline void Process()
    {
        uint32_t coreOffset = singleCoreSize * GetBlockIdx();
        if (coreOffset >= totalLength) {
            return;  // 总数据量小于核数时，本核无数据
        }
        uint32_t coreSize = (singleCoreSize > totalLength - coreOffset)
            ? (totalLength - coreOffset)
            : singleCoreSize;

        // 按块处理，兼容非整除的尾部数据
        for (uint32_t pos = 0; pos < coreSize; pos += tileLength) {
            uint32_t curLength = (tileLength > coreSize - pos)
                ? (coreSize - pos)
                : tileLength;
            CopyIn(coreOffset + pos, curLength);
            Compute(curLength);
            CopyOut(coreOffset + pos, curLength);
        }
    }

private:
    // GM -> UB：搬入本块输入数据
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t length)
    {
        LocalTensor<__half> xLocal = xQueue.AllocTensor<__half>();
        LocalTensor<__half> yLocal = yQueue.AllocTensor<__half>();
        DataCopy(xLocal, xGlobal[offset], length);
        DataCopy(yLocal, yGlobal[offset], length);
        xQueue.EnQue(xLocal);
        yQueue.EnQue(yLocal);
    }

    // 计算：z = x + y（逐元素）
    __aicore__ inline void Compute(uint32_t length)
    {
        LocalTensor<__half> xLocal = xQueue.DeQue<__half>();
        LocalTensor<__half> yLocal = yQueue.DeQue<__half>();
        LocalTensor<__half> zLocal = zQueue.AllocTensor<__half>();

        Add(zLocal, xLocal, yLocal, length);

        zQueue.EnQue(zLocal);
        xQueue.FreeTensor(xLocal);
        yQueue.FreeTensor(yLocal);
    }

    // UB -> GM：写回结果
    __aicore__ inline void CopyOut(uint32_t offset, uint32_t length)
    {
        LocalTensor<__half> zLocal = zQueue.DeQue<__half>();
        DataCopy(zGlobal[offset], zLocal, length);
        zQueue.FreeTensor(zLocal);
    }

    TPipe pipe;
    TQue<TPosition::VECIN, 1> xQueue;
    TQue<TPosition::VECIN, 1> yQueue;
    TQue<TPosition::VECOUT, 1> zQueue;
    GlobalTensor<__half> xGlobal;
    GlobalTensor<__half> yGlobal;
    GlobalTensor<__half> zGlobal;
    uint32_t totalLength = 0;
    uint32_t tileNum = 0;
    uint32_t singleCoreSize = 0;  // 本核应计算元素个数（向上取整）
    uint32_t tileLength = 0;      // 每块元素个数
};

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                  GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(AddCustomTilingData);  // 注册 TilingData 结构体类型
    GET_TILING_DATA(tilingData, tiling);           // 反序列化 tiling 参数为结构体实例
    KernelAdd op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();
}

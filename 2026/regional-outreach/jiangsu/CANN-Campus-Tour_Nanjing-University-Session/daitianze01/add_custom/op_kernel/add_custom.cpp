#include "kernel_operator.h"

#include "add_custom_tiling.h"

using namespace AscendC;

// 双缓冲：同一队列最多同时容纳 2 个 Tensor，实现搬运与计算的流水并行
constexpr int32_t BUFFER_NUM = 2;

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    // 初始化：设置 GlobalMemory 指针、切分数据并初始化队列
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                const AddCustomTilingData *tiling)
    {
        ASSERT(tiling->tileNum != 0 && "tile num can not be zero");
        // 当前核上处理的数据量
        this->blockLength = tiling->totalLength / GetBlockNum();
        this->tileNum = tiling->tileNum;
        ASSERT(blockLength % (BUFFER_NUM * tileNum) == 0 &&
               "totalLength must be divisible by BLOCK_DIM * BUFFER_NUM * tileNum");
        // 每次搬运/计算的数据量
        this->tileLength = blockLength / (BUFFER_NUM * tileNum);

        // 设置全局内存缓冲区：每个核只处理自己负责的分片
        xGm.SetGlobalBuffer((__gm__ half *)x + this->blockLength * GetBlockIdx(),
                            this->blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + this->blockLength * GetBlockIdx(),
                            this->blockLength);
        zGm.SetGlobalBuffer((__gm__ half *)z + this->blockLength * GetBlockIdx(),
                            this->blockLength);

        // 初始化本地内存队列，按 tileLength 分配 UnifiedBuffer 空间
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileLength * sizeof(half));
    }

    // 主处理流程：CopyIn -> Compute -> CopyOut 循环
    __aicore__ inline void Process()
    {
        int32_t loopCount = this->tileNum * BUFFER_NUM;
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    // 从 GlobalMemory 搬入一个分片到本地内存（Vector 侧）
    __aicore__ inline void CopyIn(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        DataCopy(xLocal, xGm[progress * this->tileLength], this->tileLength);
        DataCopy(yLocal, yGm[progress * this->tileLength], this->tileLength);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    // 执行逐元素加法：z = x + y
    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        Add(zLocal, xLocal, yLocal, this->tileLength);

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    // 将计算结果从本地内存搬回 GlobalMemory
    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[progress * this->tileLength], zLocal, this->tileLength);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;
    // 输入输出队列管理，使用双缓冲
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    GlobalTensor<half> xGm, yGm, zGm;

    uint32_t blockLength = 0;  // 每个核处理的数据量
    uint32_t tileLength = 0;   // 每次搬运/计算的数据量
    uint32_t tileNum = 0;      // 每个核上分块个数
};

// 核函数入口
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    const AddCustomTilingData *tilingData =
        reinterpret_cast<const AddCustomTilingData *>(tiling);
    KernelAdd op;
    op.Init(x, y, z, tilingData);
    op.Process();
}

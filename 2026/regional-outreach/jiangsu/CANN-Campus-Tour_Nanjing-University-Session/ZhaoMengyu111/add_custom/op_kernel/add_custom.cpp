/**
 * add_custom 算子 Kernel 侧实现（Ascend C）
 *
 * 功能：对两个 float16 张量 x、y 执行逐元素加法，结果写入 z。
 * 数学公式：z = x + y
 * 数据格式：ND；Shape：2 维 [N2, N1]
 *
 * 采用 double-buffer（BUFFER_NUM = 2）的 CopyIn -> Compute -> CopyOut 流水。
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2; // 双缓冲深度，用于隐藏搬运时延

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}

    /**
     * 初始化函数，完成全局内存地址设置与乒乓缓冲初始化。
     * @param x          输入张量 x 的全局内存地址
     * @param y          输入张量 y 的全局内存地址
     * @param z          输出张量 z 的全局内存地址
     * @param totalLength  张量元素总数（所有维度之积）
     * @param tileNum      单 AI Core 内数据分片次数
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                uint32_t totalLength, uint32_t tileNum)
    {
        this->totalLength = totalLength;
        this->tileNum = tileNum;
        // 多核切分：每个核处理 blockLength 个元素
        this->blockLength = totalLength / GetBlockNum();
        // 单次搬运/计算的分片长度
        this->tileLength = this->blockLength / tileNum;

        // 设置各核使用的全局内存缓冲区
        xGm.SetGlobalBuffer((__gm__ half *)x + GetBlockIdx() * this->blockLength,
                            this->blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + GetBlockIdx() * this->blockLength,
                            this->blockLength);
        zGm.SetGlobalBuffer((__gm__ half *)z + GetBlockIdx() * this->blockLength,
                            this->blockLength);

        // 为输入输出队列分配局部内存（双缓冲）
        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, tileLength * sizeof(half));
    }

    /**
     * 主处理流程：循环 tileNum 次，依次执行 CopyIn -> Compute -> CopyOut。
     */
    __aicore__ inline void Process()
    {
        int32_t loopCount = tileNum;
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    /** CopyIn：将 GM 上的第 progress 个分片搬运到 LocalMemory。 */
    __aicore__ inline void CopyIn(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        DataCopy(xLocal, xGm[progress * tileLength], tileLength);
        DataCopy(yLocal, yGm[progress * tileLength], tileLength);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    /** Compute：从队列取出数据，执行 z = x + y，压入输出队列。 */
    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        Add(zLocal, xLocal, yLocal, tileLength); // 逐元素加法

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    /** CopyOut：将第 progress 个分片的计算结果写回 GM。 */
    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[progress * tileLength], zLocal, tileLength);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;

    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    GlobalTensor<half> zGm;

    uint32_t totalLength = 0; // 张量元素总数
    uint32_t blockLength = 0; // 单个 AI Core 处理的元素数
    uint32_t tileNum = 0;     // 单个 AI Core 内分片次数
    uint32_t tileLength = 0;  // 单个分片的元素数
};

/**
 * 算子入口函数。
 * 最后两个入参由框架自动注入：workspace（无需使用）、tiling（Host 侧生成的切分参数）。
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    // 从 tiling 地址反序列化 Host 侧下发的切分参数
    AddCustomTilingData tilingData = *reinterpret_cast<AddCustomTilingData *>(tiling);

    KernelAddCustom op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();
}

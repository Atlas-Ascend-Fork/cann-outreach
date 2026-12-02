/**
 * @file add_custom.cpp
 * @brief 自定义算子 AddCustom 的 Kernel 侧实现（Ascend C）
 *
 * 对输入张量 x、y 执行逐元素加法：z = x + y。
 * 数据类型：float16；数据格式：ND（约定 2 维，如 [N2, N1]）。
 *
 * 实现要点：
 *   - 多 AI Core 并行：每个核处理一段连续数据；
 *   - MTE2 搬入 -> 向量加法 -> MTE3 搬出，队列 BUFFER_NUM 重实现双缓冲；
 *   - 尾块按 32B（fp16 下 16 个元素）对齐处理。
 */
#include "kernel_operator.h"

namespace {
constexpr uint32_t BUFFER_NUM = 2; // 队列深度（double buffer）
constexpr uint32_t ALIGN_NUM = 16; // fp16: 32B 对应 16 个元素
} // namespace

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}

    /**
     * @brief 初始化：划分本核处理区间并初始化队列
     * @param totalLength 张量总元素个数
     * @param tileLength  单次搬入 UB 的元素个数（Host 侧已做 16 对齐）
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength, uint32_t tileLength)
    {
        uint32_t blockIdx = GetBlockIdx();
        uint32_t blockNum = GetBlockNum();

        // 均匀划分：本核处理的元素个数 count 及起始偏移 start
        uint32_t perCore = (totalLength + blockNum - 1U) / blockNum;
        uint32_t start = blockIdx * perCore;
        this->count = 0;
        if (start < totalLength) {
            uint32_t remain = totalLength - start;
            this->count = (perCore < remain) ? perCore : remain;
        }
        this->tileLength = tileLength;
        this->tileNum = (this->count + tileLength - 1U) / tileLength;

        xGm.SetGlobalBuffer((__gm__ half*)x + start, this->count);
        yGm.SetGlobalBuffer((__gm__ half*)y + start, this->count);
        zGm.SetGlobalBuffer((__gm__ half*)z + start, this->count);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        for (uint32_t i = 0; i < this->tileNum; ++i) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    /**
     * @brief 计算第 progress 个分片需要搬运的元素个数
     *
     * 尾块向上对齐到 32B（16 个 fp16 元素）；尾部多读/多写的
     * 元素落在张量 32B 对齐的分配范围内，不影响结果正确性。
     */
    __aicore__ inline uint32_t GetCopyLen(uint32_t progress) const
    {
        uint32_t offset = progress * this->tileLength;
        uint32_t len = this->count - offset;
        len = (len < this->tileLength) ? len : this->tileLength;
        uint32_t copyLen = ((len + ALIGN_NUM - 1U) / ALIGN_NUM) * ALIGN_NUM;
        return (copyLen < this->tileLength) ? copyLen : this->tileLength;
    }

    __aicore__ inline void CopyIn(uint32_t progress)
    {
        uint32_t offset = progress * this->tileLength;
        uint32_t copyLen = GetCopyLen(progress);
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        DataCopy(xLocal, xGm[offset], copyLen);
        DataCopy(yLocal, yGm[offset], copyLen);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(uint32_t progress)
    {
        uint32_t copyLen = GetCopyLen(progress);
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();
        Add(zLocal, xLocal, yLocal, copyLen); // zLocal = xLocal + yLocal
        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(uint32_t progress)
    {
        uint32_t offset = progress * this->tileLength;
        uint32_t copyLen = GetCopyLen(progress);
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[offset], zLocal, copyLen);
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
    uint32_t tileLength = 0; // 单片长度（Host 侧 16 对齐）
    uint32_t tileNum = 0;    // 本核分片数
    uint32_t count = 0;      // 本核处理的有效元素个数
};

/**
 * @brief 算子入口函数
 *
 * tiling data 布局与 Host 侧 TilingFunc 一致：
 *   [0] totalLength, [1] tileLength
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    __gm__ uint32_t* tilingData = (__gm__ uint32_t*)tiling;
    uint32_t totalLength = tilingData[0];
    uint32_t tileLength = tilingData[1];

    KernelAddCustom op;
    op.Init(x, y, z, totalLength, tileLength);
    op.Process();
}

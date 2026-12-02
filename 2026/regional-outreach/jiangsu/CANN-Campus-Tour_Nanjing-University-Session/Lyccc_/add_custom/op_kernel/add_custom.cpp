/**
 * @file add_custom.cpp
 * @brief Ascend C 算子 add_custom 的 Kernel 侧实现
 * @brief 对输入张量 x、y 执行逐元素加法: z = x + y
 *
 * 数据类型: float16 (half)
 * 数据格式: ND, Shape 为二维 [N2, N1]
 */

#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

/* 双 Buffer Ping-Pong, 用于搬运与计算流水并行 */
constexpr int32_t BUFFER_NUM = 2;

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}

    /**
     * 初始化: 设置全局内存、计算分片信息、初始化队列
     * @param x 输入张量 x 的 GM 地址
     * @param y 输入张量 y 的 GM 地址
     * @param z 输出张量 z 的 GM 地址
     * @param totalLength 张量元素总数 N2 * N1
     * @param tileLength 每个分片的元素个数
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength, uint32_t tileLength)
    {
        this->totalLength = totalLength;
        this->tileLength = tileLength;
        this->tileNum = totalLength / tileLength;
        this->lastTileLength = totalLength % tileLength;

        xGm.SetGlobalBuffer((__gm__ half *)x, totalLength);
        yGm.SetGlobalBuffer((__gm__ half *)y, totalLength);
        zGm.SetGlobalBuffer((__gm__ half *)z, totalLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, tileLength * sizeof(half));
    }

    /**
     * 主流程: 按 tile 循环 搬入 -> 计算 -> 搬出
     * 对不能被 tileLength 整除的尾部单独处理
     */
    __aicore__ inline void Process()
    {
        for (int32_t i = 0; i < this->tileNum; i++) {
            CopyIn(i, this->tileLength);
            Compute(i, this->tileLength);
            CopyOut(i, this->tileLength);
        }
        if (this->lastTileLength > 0) {
            CopyIn(this->tileNum, this->lastTileLength);
            Compute(this->tileNum, this->lastTileLength);
            CopyOut(this->tileNum, this->lastTileLength);
        }
    }

private:
    /** 搬入: 从 Global Memory 拷贝一个 tile 到 Local Memory */
    __aicore__ inline void CopyIn(int32_t progress, uint32_t length)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        DataCopy(xLocal, xGm[progress * this->tileLength], length);
        DataCopy(yLocal, yGm[progress * this->tileLength], length);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    /** 计算: zLocal = xLocal + yLocal */
    __aicore__ inline void Compute(int32_t progress, uint32_t length)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        Add(zLocal, xLocal, yLocal, length);

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    /** 搬出: 将计算结果从 Local Memory 拷贝回 Global Memory */
    __aicore__ inline void CopyOut(int32_t progress, uint32_t length)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[progress * this->tileLength], zLocal, length);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    GlobalTensor<half> zGm;

    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;

    uint32_t totalLength = 0;    /* 元素总数 N2 * N1 */
    uint32_t tileLength = 1;     /* 每个分片的元素个数 */
    uint32_t tileNum = 0;        /* 完整分片的数量 */
    uint32_t lastTileLength = 0; /* 尾部分片的元素个数 */
};

/**
 * Kernel 入口函数
 * @param tiling 由 Host 侧下发的 tiling 数据
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelAddCustom op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileLength);
    op.Process();
}

/**
 * add_custom 算子 Kernel 侧实现
 * 
 * 功能：对两个输入张量 x、y 执行逐元素加法，z = x + y
 * 形状：2 维 [N2, N1]
 * 数据类型：float16
 * 数据格式：ND
 */

#include "kernel_operator.h"

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                uint32_t totalLength, uint32_t tileNum)
    {
        // 设置全局内存地址
        xGlobal.SetGlobalBuffer((__half *)x, totalLength);
        yGlobal.SetGlobalBuffer((__half *)y, totalLength);
        zGlobal.SetGlobalBuffer((__half *)z, totalLength);

        // 初始化队列
        pipeBuilder.InitBuffer(inQueueX, 1, TILE_LENGTH * sizeof(half));
        pipeBuilder.InitBuffer(inQueueY, 1, TILE_LENGTH * sizeof(half));
        pipeBuilder.InitBuffer(outQueueZ, 1, TILE_LENGTH * sizeof(half));

        this->tileNum = tileNum;
        this->totalLength = totalLength;
    }

    __aicore__ inline void Process()
    {
        // 计算每个 block 处理的数据量
        uint32_t coreIdx = GetBlockIdx();
        uint32_t coreNum = GetBlockNum();

        // 按核数均分数据
        uint32_t perCore = (totalLength + coreNum - 1) / coreNum;
        uint32_t start = coreIdx * perCore;
        uint32_t end = start + perCore;
        if (end > totalLength) {
            end = totalLength;
        }

        // 分 tile 处理
        for (uint32_t i = start; i < end; i += TILE_LENGTH) {
            uint32_t currentTile = Min(end - i, TILE_LENGTH);

            // 从 Global Memory 拷贝到 Local Memory
            CopyIn(xGlobal[i], yGlobal[i], currentTile);

            // 执行加法运算
            Compute(currentTile);

            // 将结果写回 Global Memory
            CopyOut(zGlobal[i], currentTile);
        }
    }

private:
    __aicore__ inline void CopyIn(__gm__ half *xPtr, __gm__ half *yPtr, uint32_t len)
    {
        // 拷贝输入 x
        LocalTensor<half> xLocal = inQueueX.AllocateTensor<half>();
        DataCopy(xLocal, xPtr, len);

        // 拷贝输入 y
        LocalTensor<half> yLocal = inQueueY.AllocateTensor<half>();
        DataCopy(yLocal, yPtr, len);
    }

    __aicore__ inline void Compute(uint32_t len)
    {
        // 获取输入输出 LocalTensor
        LocalTensor<half> xLocal = inQueueX.AllocateTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocateTensor<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocateTensor<half>();

        // 逐元素加法：z = x + y
        Add(zLocal, xLocal, yLocal, len);
    }

    __aicore__ inline void CopyOut(__gm__ half *zPtr, uint32_t len)
    {
        // 拷贝结果到 Global Memory
        LocalTensor<half> zLocal = outQueueZ.AllocateTensor<half>();
        DataCopy(zPtr, zLocal, len);
    }

private:
    // 常量定义
    static constexpr uint32_t TILE_LENGTH = 1024;  // 每个 tile 处理 1024 个元素

    // 全局内存张量
    GlobalTensor<half> xGlobal;
    GlobalTensor<half> yGlobal;
    GlobalTensor<half> zGlobal;

    // 输入输出队列
    TPBuf inQueueX;
    TPBuf inQueueY;
    TPBuf outQueueZ;

    // Pipe 构建器
    TPnc1Init pipeBuilder;

    // 数据长度
    uint32_t totalLength;
    uint32_t tileNum;
};

// 算子入口函数
extern "C" __global__ __aicore__ void add_custom(
    GM_ADDR x,
    GM_ADDR y,
    GM_ADDR z,
    GM_ADDR workspace,
    GM_ADDR tilingData)
{
    // 从 tiling 数据中获取参数
    REGISTER-TILE-CLASS(TilingData, AddCustomTilingData);
    AddCustomTilingData tiling = tilingData->getTilingData();

    // 创建算子实例
    KernelAddCustom op;

    // 初始化
    op.Init(x, y, z, tiling->totalLength, tiling->tileNum);

    // 执行计算
    op.Process();
}
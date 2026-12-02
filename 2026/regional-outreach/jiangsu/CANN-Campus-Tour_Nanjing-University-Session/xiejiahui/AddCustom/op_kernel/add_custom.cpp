/**
 * @file    add_custom.cpp
 * @brief   add_custom 算子 Kernel 实现：z = x + y（逐元素加法）
 *
 * x、y、z 均为 2 维 [N2, N1] 张量，数据类型 float16，数据格式 ND。
 * ND 格式下 2 维张量在内存中连续存放，Kernel 把整个张量按
 * totalLength = N2 * N1 个元素的一维数组处理：
 *   - Host 侧 Tiling 计算 totalLength，通过 TilingData 传入；
 *   - Kernel 将数据在所有 AI Core 上均匀切分（余数分给前面的核），
 *     每个核按不超过 MAX_TILE_LEN 个元素的 tile 循环执行
 *     "搬入 -> 计算 -> 搬出"，最后一块自动处理不足一个 tile 的尾部。
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

// 每个队列的缓冲份数：单缓冲，按 tile 顺序循环，简单且正确
//（如需更高性能可改为双缓冲流水）
constexpr uint32_t BUFFER_NUM = 1;
// 单个 tile 的最大元素个数（half 类型），取 256 的整数倍以对齐向量指令
constexpr uint32_t MAX_TILE_LEN = 256;

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}

    /**
     * @brief 初始化：按 AI Core 切分数据，绑定全局/本地内存
     * @param totalLength 总元素个数（N2 * N1）
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength)
    {
        this->totalLength = totalLength;

        // 按核均分：前 (totalLength % coreNum) 个核各多分 1 个元素
        uint32_t coreNum = GetBlockNum();
        uint32_t coreIdx = GetBlockIdx();
        uint32_t baseLen = totalLength / coreNum;
        uint32_t remain = totalLength % coreNum;
        this->coreLen = baseLen + (coreIdx < remain ? 1u : 0u);
        this->startOffset = coreIdx * baseLen + (coreIdx < remain ? coreIdx : remain);

        // 绑定全局内存（整张量，拷贝时按 offset 定位）
        xGm.SetGlobalBuffer((__gm__ half *)x, totalLength);
        yGm.SetGlobalBuffer((__gm__ half *)y, totalLength);
        zGm.SetGlobalBuffer((__gm__ half *)z, totalLength);

        // 为每个队列分配本地内存：每份缓冲可容纳 MAX_TILE_LEN 个元素
        pipe.InitBuffer(xQueue, BUFFER_NUM, MAX_TILE_LEN * sizeof(half));
        pipe.InitBuffer(yQueue, BUFFER_NUM, MAX_TILE_LEN * sizeof(half));
        pipe.InitBuffer(zQueue, BUFFER_NUM, MAX_TILE_LEN * sizeof(half));
    }

    /**
     * @brief 核心处理：按 tile 循环完成 搬入 -> 计算 -> 搬出
     */
    __aicore__ inline void Process()
    {
        uint32_t done = 0;
        while (done < coreLen) {
            // 最后一块可能不足 MAX_TILE_LEN，按实际剩余长度处理
            uint32_t curLen = (coreLen - done > MAX_TILE_LEN) ? MAX_TILE_LEN : (coreLen - done);
            uint32_t offset = startOffset + done;
            CopyIn(offset, curLen);
            Compute(curLen);
            CopyOut(offset, curLen);
            done += curLen;
        }
    }

private:
    // 搬入：把 x、y 从全局内存拷贝到本地内存并入队
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t len)
    {
        LocalTensor<half> xLocal = xQueue.AllocTensor<half>();
        LocalTensor<half> yLocal = yQueue.AllocTensor<half>();
        DataCopy(xLocal, xGm[offset], len);
        DataCopy(yLocal, yGm[offset], len);
        xQueue.EnQue(xLocal);
        yQueue.EnQue(yLocal);
    }

    // 计算：出队 x、y，调用向量 Add 指令完成逐元素加法，结果入队
    __aicore__ inline void Compute(uint32_t len)
    {
        LocalTensor<half> xIn = xQueue.DeQue<half>();
        LocalTensor<half> yIn = yQueue.DeQue<half>();
        LocalTensor<half> zOut = zQueue.AllocTensor<half>();
        Add(zOut, xIn, yIn, len);   // z = x + y
        zQueue.EnQue<half>(zOut);
        // 释放输入张量供下一轮复用
        xQueue.FreeTensor(xIn);
        yQueue.FreeTensor(yIn);
    }

    // 搬出：出队 z 并写回全局内存
    __aicore__ inline void CopyOut(uint32_t offset, uint32_t len)
    {
        LocalTensor<half> zOut = zQueue.DeQue<half>();
        DataCopy(zGm[offset], zOut, len);
        zQueue.FreeTensor(zOut);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> xQueue, yQueue;   // 输入队列
    TQue<QuePosition::VECOUT, BUFFER_NUM> zQueue;          // 输出队列
    GlobalTensor<half> xGm, yGm, zGm;                      // 全局内存
    uint32_t totalLength = 0;   // 总元素个数
    uint32_t coreLen = 0;       // 当前核负责的元素个数
    uint32_t startOffset = 0;   // 当前核的起始偏移
};

/**
 * @brief Kernel 入口函数（函数名 add_custom 与算子类型 AddCustom 对应）
 * @param x, y 输入张量全局地址
 * @param z    输出张量全局地址
 * @param workspace 框架追加的 workspace 地址（本算子未使用）
 * @param tiling 框架追加的 Host 侧 Tiling 数据地址
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    // 注册默认 TilingData 类型（必须与 Host 侧注册的类型一致）
    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    // 获取 Host 侧传入的 Tiling 参数
    GET_TILING_DATA(tilingData, tiling);

    KernelAddCustom op;
    op.Init(x, y, z, tilingData.totalLength);
    op.Process();
}

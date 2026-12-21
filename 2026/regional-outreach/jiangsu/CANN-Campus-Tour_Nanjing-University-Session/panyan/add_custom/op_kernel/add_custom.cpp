/**
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 *
 * add_custom 算子核函数 (Kernel) —— Ascend C
 *
 * 功能  : 逐元素加法  z = x + y
 * 输入  : x, y   float16, ND, shape [N2, N1]
 * 输出  : z      float16, ND, shape [N2, N1]
 *
 * 说明  : ND 格式 2 维数据在内存中连续存放, 等价于 N2*N1 个元素的 flat 向量,
 *         因此按"总元素数"做核间 / 核内切分即可, 无需单独处理行列。
 *         支持任意 totalLength: 核间不均分时前 formerNum 个核为大块核, 核内主块
 *         之后可能有尾块 lastTileLength。尾块长度已按 datablock(32B) 向上对齐,
 *         冗余元素参与 elewise 计算, 结果只写回有效区间。
 *         所有切分参数(offset / blockLength / tileNum / lastTileLength)均由 Host 侧
 *         TilingFunc 逐核算好并序列化, Kernel 侧按 GetBlockIdx() 直接索引读取。
 * 并行  : 核间并行(GetBlockIdx) + 核内 tile 并行 + 双缓冲流水(BUFFER_NUM=2)
 */

#include "kernel_operator.h"
#include "add_custom_tiling.h"

using optiling::AddCustomTilingData;  // 将 Tiling 结构体引入当前作用域

namespace {
using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;  // 每队列缓冲份数(num=2 开启双缓冲, 实现流水重叠)

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    // 初始化: 按核序号从 tiling 数组读取本核切分参数 -> 设置 GlobalTensor
    // 起点与长度 -> 分配片上缓冲
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                               const AddCustomTilingData &tiling)
    {
        this->totalLength = tiling.totalLength;
        this->alignNum = tiling.alignNum;
        this->tileLength = tiling.tileLength;  // 主块长度(所有核相同)

        const uint32_t blockIdx = GetBlockIdx();
        // 从 Host 侧序列化的数组中读取本核参数
        this->blockLength = tiling.blockLengths[blockIdx];
        this->tileNum = tiling.tileNums[blockIdx];
        this->lastTileLength = tiling.lastTileLengths[blockIdx];
        const uint32_t offset = tiling.offsets[blockIdx];

        // blockLength 为 0 表示总数据不足一个 datablock 均分到该核, 该核不处理数据
        if (this->blockLength == 0) {
            return;
        }

        // 设置本核 x / y / z 的 GlobalTensor 起点与长度
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x) + offset, this->blockLength);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y) + offset, this->blockLength);
        zGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(z) + offset, this->blockLength);

        // 片上缓冲按"主块与尾块的最大值"分配(单位: 字节); 尾块场景主块可能为 0
        const uint32_t initBufferLength =
            (this->tileLength > this->lastTileLength) ? this->tileLength : this->lastTileLength;
        pipe.InitBuffer(inQueueX, BUFFER_NUM, initBufferLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, initBufferLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, initBufferLength * sizeof(half));
    }

    // 主流程: 主块循环 + 可选尾块, CopyIn -> Compute -> CopyOut 三阶段流水
    __aicore__ inline void Process()
    {
        if (this->blockLength == 0) {
            return;  // 本核无数据, 直接返回
        }

        // ---- 主块: 每块长度 tileLength, 双缓冲循环次数 = tileNum * BUFFER_NUM ----
        const int32_t mainLoopCount = this->tileNum * BUFFER_NUM;
        for (int32_t i = 0; i < mainLoopCount; i++) {
            CopyIn(i, this->tileLength);
            Compute(i, this->tileLength);
            CopyOut(i, this->tileLength);
        }

        // ---- 尾块: 长度 lastTileLength(已 datablock 对齐), 仅存在时处理 ----
        if (this->lastTileLength > 0) {
            const int32_t tailIdx = this->tileNum;  // 尾块紧跟最后一个主块
            CopyIn(tailIdx, this->lastTileLength);
            Compute(tailIdx, this->lastTileLength);
            CopyOut(tailIdx, this->lastTileLength);
        }
    }

private:
    // GM -> UB: 将输入从全局内存搬入向量输入队列, 本次搬运 len 个元素
    __aicore__ inline void CopyIn(int32_t progress, uint32_t len)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        DataCopy(xLocal, xGm[progress * this->tileLength], len);
        DataCopy(yLocal, yGm[progress * this->tileLength], len);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    // 向量加法: z = x + y, 本次计算 len 个元素(尾块冗余元素参与计算, 结果安全)
    __aicore__ inline void Compute(int32_t progress, uint32_t len)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();
        Add(zLocal, xLocal, yLocal, len);
        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    // UB -> GM: 将计算结果从向量输出队列搬回全局内存, 本次搬回 len 个元素
    // len 为 datablock 对齐长度, DataCopy 越界部分写入的是本核 buffer 内的冗余区,
    // 不会越过 z 的有效数据区(尾块位于本核数据末尾, 对齐冗余在 GM buffer 内合法)。
    __aicore__ inline void CopyOut(int32_t progress, uint32_t len)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[progress * this->tileLength], zLocal, len);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueY;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueueZ;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    GlobalTensor<half> zGm;
    uint32_t totalLength = 0;
    uint32_t blockLength = 0;     // 本核处理的数据量(datablock 对齐)
    uint32_t tileNum = 0;         // 本核主块个数
    uint32_t tileLength = 0;     // 主块长度(datablock 对齐)
    uint32_t lastTileLength = 0;  // 本核尾块长度(datablock 对齐), 0 表示无尾块
    uint32_t alignNum = 0;        // 一个 datablock 的元素个数
};
}  // namespace

// 算子核函数入口
// 注意: 参数顺序固定为 输入(x, y), 输出(z), workspace, tiling, 请勿调整
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace,
                                                 GM_ADDR tiling)
{
    // 反序列化 tiling 参数为 AddCustomTilingData 结构体
    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);

    KernelAdd op;
    op.Init(x, y, z, tilingData);
    op.Process();
}
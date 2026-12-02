#include "kernel_operator.h"
#include "add_custom_tiling.h"

constexpr int32_t BUFFER_NUM = 2;       // 队列深度为 2：搬入/搬出与计算重叠，隐藏搬运时延
constexpr uint32_t TILE_LENGTH = 8192;  // 单个分块的最大元素个数（8192 个 half = 16KB），减少搬运次数

// KernelAdd 算子类：基于 TQue 双缓冲的"搬入(MTE2) -> 计算(V) -> 搬出(MTE3)"流水操作
class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    // 初始化函数：多核并行切分数据，设置当前核处理的 Global Memory 地址范围并分配 UB 缓冲
    __aicore__ inline void Init(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z, uint32_t totalLength)
    {
        const uint32_t blockNum = AscendC::GetBlockNum();
        const uint32_t blockIdx = AscendC::GetBlockIdx();
        ascendc_assert(totalLength > 0, "totalLength can not be zero.\n");
        ascendc_assert(blockNum > 0, "block num can not be zero.\n");

        // 数据总量平均分配到 blockNum 个核；最后一个核处理剩余数据，
        // 保证任意 2 维 shape（元素总数不要求被核数整除）都能被完整覆盖
        this->baseLength = totalLength / blockNum;
        this->startOffset = this->baseLength * blockIdx;
        this->blockLength = (blockIdx == blockNum - 1) ? (totalLength - this->startOffset) : this->baseLength;

        xGm.SetGlobalBuffer((__gm__ DTYPE_X *)(x + this->startOffset * sizeof(DTYPE_X)), this->blockLength);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y *)(y + this->startOffset * sizeof(DTYPE_Y)), this->blockLength);
        zGm.SetGlobalBuffer((__gm__ DTYPE_Z *)(z + this->startOffset * sizeof(DTYPE_Z)), this->blockLength);

        // 为输入输出 Queue 分配双缓冲内存：3 个队列 x 2 份 x 16KB = 96KB，在 UB 容量范围内
        pipe.InitBuffer(inQueueX, BUFFER_NUM, TILE_LENGTH * sizeof(DTYPE_X));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, TILE_LENGTH * sizeof(DTYPE_Y));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, TILE_LENGTH * sizeof(DTYPE_Z));
    }

    // 核心处理函数：按 TILE_LENGTH 分块，CopyIn(i+1) 与 Compute(i)/CopyOut(i) 通过
    // 双缓冲自动重叠，无需手工同步
    __aicore__ inline void Process()
    {
        const uint32_t tileNum = (this->blockLength + TILE_LENGTH - 1) / TILE_LENGTH;
        for (uint32_t i = 0; i < tileNum; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    // 当前分块的实际元素个数（末尾分块可能不足 TILE_LENGTH）
    __aicore__ inline uint32_t GetTileCount(uint32_t progress) const
    {
        const uint32_t offset = progress * TILE_LENGTH;
        const uint32_t remain = this->blockLength - offset;
        return (remain < TILE_LENGTH) ? remain : TILE_LENGTH;
    }

    // 搬入函数：将当前分块的 x、y 从 Global Memory 搬入 Local Memory
    __aicore__ inline void CopyIn(uint32_t progress)
    {
        const uint32_t offset = progress * TILE_LENGTH;
        AscendC::LocalTensor<DTYPE_X> xLocal = inQueueX.AllocTensor<DTYPE_X>();
        AscendC::LocalTensor<DTYPE_Y> yLocal = inQueueY.AllocTensor<DTYPE_Y>();
        AscendC::DataCopy(xLocal, xGm[offset], GetTileCount(progress));
        AscendC::DataCopy(yLocal, yGm[offset], GetTileCount(progress));
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    // 计算函数：z = x + y（逐元素加法）
    __aicore__ inline void Compute(uint32_t progress)
    {
        AscendC::LocalTensor<DTYPE_X> xLocal = inQueueX.DeQue<DTYPE_X>();
        AscendC::LocalTensor<DTYPE_Y> yLocal = inQueueY.DeQue<DTYPE_Y>();
        AscendC::LocalTensor<DTYPE_Z> zLocal = outQueueZ.AllocTensor<DTYPE_Z>();
        AscendC::Add(zLocal, xLocal, yLocal, GetTileCount(progress));
        outQueueZ.EnQue<DTYPE_Z>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    // 搬出函数：将计算结果从 Local Memory 搬出到 Global Memory
    __aicore__ inline void CopyOut(uint32_t progress)
    {
        AscendC::LocalTensor<DTYPE_Z> zLocal = outQueueZ.DeQue<DTYPE_Z>();
        AscendC::DataCopy(zGm[progress * TILE_LENGTH], zLocal, GetTileCount(progress));
        outQueueZ.FreeTensor(zLocal);
    }

    AscendC::TPipe pipe;  // TPipe 内存管理对象
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;    // 输入数据 Queue，双缓冲
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> outQueueZ;            // 输出数据 Queue，双缓冲
    AscendC::GlobalTensor<DTYPE_X> xGm;
    AscendC::GlobalTensor<DTYPE_Y> yGm;
    AscendC::GlobalTensor<DTYPE_Z> zGm;
    uint32_t baseLength;    // 每个核平均分配到的数据长度
    uint32_t startOffset;   // 当前核数据在整个张量中的起始元素偏移
    uint32_t blockLength;   // 当前核实际需要处理的数据长度
};

// 核函数入口：由框架调用，在 AI Core 上执行
extern "C" __global__ __aicore__ void add_custom(
    __gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z, __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
    AscendC::InitSocState();

    REGISTER_TILING_DEFAULT(AddCustomTilingData);  // 注册 TilingData 结构体类型
    GET_TILING_DATA(tilingData, tiling);           // 反序列化 tiling 参数为结构体实例

    KernelAdd op;
    op.Init(x, y, z, tilingData.totalLength);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}

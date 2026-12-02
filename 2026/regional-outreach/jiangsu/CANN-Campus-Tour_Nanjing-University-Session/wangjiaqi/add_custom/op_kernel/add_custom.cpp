/*
 * add_custom —— Kernel 侧（Device）算子实现
 *
 * 功能   : z = x + y（逐元素加法）
 * 输入   : x, y  —— float16, ND
 * 输出   : z      —— float16, ND
 * 形状   : 任意维度（规格为 2 维 [N2, N1]），Kernel 按元素总数处理
 *
 * 编程范式（Ascend C 矢量编程范式）:
 *   CopyIn  -> Compute -> CopyOut  三级流水，配合双缓冲（BUFFER_NUM=2）实现搬运/计算重叠。
 *
 * 并行与分块策略（对任意 totalLength 均正确，且保证 32Byte 对齐）:
 *   - Host 侧 Tiling 通过 SetBlockDim 指定参与计算的 AI Core 数 blockNum；
 *   - 每个 Core 负责一段连续区间：start = idx * alignedLen，
 *     其中 alignedLen = ceil(ceil(totalLength / blockNum) / 16) * 16，
 *     16 个元素（float16 下正好 32Byte），从而保证每个 Core 的起始地址 32Byte 对齐；
 *   - 每个 Core 的实际计算长度 coreLen = min(alignedLen, totalLength - start)，
 *     当 start >= totalLength 时该 Core 为空（不处理），天然覆盖“尾部”与“空闲 Core”两种情况；
 *   - Core 内部按 TILE_LEN（16 的倍数）逐 Tile 处理，最后一个 Tile 为尾部，由 DataCopy 自动处理。
 */
#include "kernel_operator.h"
using namespace AscendC;

constexpr int32_t BUFFER_NUM  = 2;    // 双缓冲槽位数（搬运/计算重叠）
constexpr int32_t TILE_LEN    = 512;  // 每个 Tile 的元素个数（16 的倍数 -> 32Byte 对齐）
constexpr int32_t ALIGN_ELEM  = 16;   // 对齐粒度：16 个 float16 元素 = 32Byte

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    // 初始化：确定本 Core 负责的区间 [start, start + coreLen)，并为搬运队列分配 UB 内存
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength)
    {
        const uint32_t blockNum = AscendC::GetBlockNum();
        const uint32_t idx      = AscendC::GetBlockIdx();

        // 每 Core 平均长度向上取整，再对齐到 ALIGN_ELEM 的倍数，保证 start 地址 32Byte 对齐
        uint32_t rawLen     = (totalLength + blockNum - 1) / blockNum;  // ceil(totalLength / blockNum)
        uint32_t alignedLen = ((rawLen + ALIGN_ELEM - 1) / ALIGN_ELEM) * ALIGN_ELEM;
        if (alignedLen == 0) {
            alignedLen = ALIGN_ELEM;
        }

        this->start = idx * alignedLen;
        // 实际处理长度：截断到剩余总量；start 越界则本 Core 为空
        if (this->start < totalLength) {
            uint32_t remain  = totalLength - this->start;
            this->coreLen = (alignedLen < remain) ? alignedLen : remain;
        } else {
            this->coreLen = 0;
        }

        // 设定各 Core 的 GM 起始地址与长度
        xGm.SetGlobalBuffer((__gm__ DTYPE_X *)x + this->start, this->coreLen);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y *)y + this->start, this->coreLen);
        zGm.SetGlobalBuffer((__gm__ DTYPE_Z *)z + this->start, this->coreLen);

        // 通过 Pipe 为搬运队列分配 UB 内存（单位：字节），每个队列 BUFFER_NUM 个槽位
        pipe.InitBuffer(inQueueX,  BUFFER_NUM, TILE_LEN * sizeof(DTYPE_X));
        pipe.InitBuffer(inQueueY,  BUFFER_NUM, TILE_LEN * sizeof(DTYPE_Y));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, TILE_LEN * sizeof(DTYPE_Z));
    }

    // 核心处理：按 Tile 遍历本 Core 的区间
    __aicore__ inline void Process()
    {
        if (this->coreLen == 0) {
            return;
        }
        for (uint32_t off = 0; off < this->coreLen; off += TILE_LEN) {
            uint32_t len = this->coreLen - off;
            if (len > TILE_LEN) {
                len = TILE_LEN;
            }
            CopyIn(off, len);
            Compute(off, len);
            CopyOut(off, len);
        }
    }

private:
    // Stage1 搬入：GM -> UB（x、y）
    __aicore__ inline void CopyIn(uint32_t off, uint32_t len)
    {
        LocalTensor<DTYPE_X> xLocal = inQueueX.AllocTensor<DTYPE_X>();
        LocalTensor<DTYPE_Y> yLocal = inQueueY.AllocTensor<DTYPE_Y>();
        DataCopy(xLocal, xGm[off], len);
        DataCopy(yLocal, yGm[off], len);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    // Stage2 计算：z = x + y（UB 内矢量加法）
    __aicore__ inline void Compute(uint32_t off, uint32_t len)
    {
        LocalTensor<DTYPE_X> xLocal = inQueueX.DeQue<DTYPE_X>();
        LocalTensor<DTYPE_Y> yLocal = inQueueY.DeQue<DTYPE_Y>();
        LocalTensor<DTYPE_Z> zLocal = outQueueZ.AllocTensor<DTYPE_Z>();
        Add(zLocal, xLocal, yLocal, len);
        outQueueZ.EnQue<DTYPE_Z>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    // Stage3 搬出：UB -> GM（z）
    __aicore__ inline void CopyOut(uint32_t off, uint32_t len)
    {
        LocalTensor<DTYPE_Z> zLocal = outQueueZ.DeQue<DTYPE_Z>();
        DataCopy(zGm[off], zLocal, len);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;                                             // Pipe 内存管理对象
    TQue<QuePosition::VECIN,  BUFFER_NUM> inQueueX, inQueueY; // 输入队列（VECIN）
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;           // 输出队列（VECOUT）
    GlobalTensor<DTYPE_X> xGm;    // 输入 x 的 GM 张量
    GlobalTensor<DTYPE_Y> yGm;    // 输入 y 的 GM 张量
    GlobalTensor<DTYPE_Z> zGm;    // 输出 z 的 GM 张量
    uint32_t start;               // 本 Core 负责区间的起始元素下标
    uint32_t coreLen;             // 本 Core 实际处理的元素个数
};

// 核函数入口：参数顺序固定为 输入(x,y) -> 输出(z) -> workspace -> tiling
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);   // 反序列化 Host 侧写入的 TilingData
    KernelAdd op;
    op.Init(x, y, z, tiling_data.totalLength);
    op.Process();
}

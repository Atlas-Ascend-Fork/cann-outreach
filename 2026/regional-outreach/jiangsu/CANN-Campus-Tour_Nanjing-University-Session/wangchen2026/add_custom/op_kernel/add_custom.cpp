/**
 * @file add_custom.cpp
 * @brief add_custom 算子核函数（Kernel）侧（AICPU）实现，使用 Ascend C 编程语言。
 *
 * 算子定义：z = x + y（逐元素加法）
 *   - 输入：x, y   float16 / ND / 2 维 [N2, N1]
 *   - 输出：z       float16 / ND / 2 维 [N2, N1]
 *
 * 实现要点：
 *   1. 多核切分：总数据量按 GetBlockNum() 个核均匀切分，前 remainder 个核各多取
 *      1 个元素，保证数据不丢、不重；
 *   2. 核内分块：每核数据切分为 TILE_LENGTH 长度的整块，至多一个尾块；
 *   3. 流水执行：TPipe/TQue 双缓冲（num=2），MTE2 搬入 / Vector 计算 / MTE3 搬出
 *      跨数据块重叠执行；
 *   4. 尾块处理：搬入/搬出统一使用 DataCopyPad，按有效字节数精确搬运（不要求
 *      32B 对齐，也不会越界访问）；尾块计算长度向上取 16 元素（32B）的整数倍
 *      以满足 Vector 计算对齐约束，搬出时只搬回有效数据。
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;      // 双缓冲（InitBuffer 的 num 参数）
constexpr uint32_t TILE_LENGTH = 1024; // 整块长度（元素个数），16（32B）的整数倍
constexpr uint32_t ALIGN_NUM = 16;     // 32B 对齐单位（元素个数）= 32 / sizeof(half)

template <class DTYPE_X, class DTYPE_Y, class DTYPE_Z>
class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom()
    {
        this->blockIdx = 0;
        this->blockLen = 0;
        this->offset = 0;
    }

    /**
     * 初始化：计算本核的数据段（起点偏移、长度），设置 GM 视图并初始化队列缓冲。
     * 参数 x/y/z 为全量数据的 GM 地址，本核只处理其中一段。
     */
    __aicore__ inline void Init(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z,
                                const AddCustomTilingData &tilingData)
    {
        this->blockIdx = GetBlockIdx();
        // 前 remainder 个核各多取 1 个元素
        this->blockLen = tilingData.baseLength + (this->blockIdx < tilingData.remainder ? 1 : 0);
        // 本核数据段在整张量中的起始元素偏移：i * base + min(i, remainder)
        this->offset = this->blockIdx * tilingData.baseLength +
                       (this->blockIdx < tilingData.remainder ? this->blockIdx : tilingData.remainder);
        if (this->blockLen == 0) {
            return; // 数据量小于核数时，部分核没有数据，直接返回
        }

        xGm.SetGlobalBuffer((__gm__ DTYPE_X *)(x + this->offset * sizeof(DTYPE_X)), this->blockLen);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y *)(y + this->offset * sizeof(DTYPE_Y)), this->blockLen);
        zGm.SetGlobalBuffer((__gm__ DTYPE_Z *)(z + this->offset * sizeof(DTYPE_Z)), this->blockLen);

        // 初始化双缓冲队列，单块缓冲字节数 = TILE_LENGTH * sizeof(T)
        pipe.InitBuffer(inQueueX, BUFFER_NUM, TILE_LENGTH * sizeof(DTYPE_X));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, TILE_LENGTH * sizeof(DTYPE_Y));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, TILE_LENGTH * sizeof(DTYPE_Z));
    }

    /**
     * 主循环：处理本核的全部整块与尾块。
     */
    __aicore__ inline void Process()
    {
        if (this->blockLen == 0) {
            return;
        }
        // 整块
        uint32_t tileNum = this->blockLen / TILE_LENGTH;
        for (uint32_t i = 0; i < tileNum; ++i) {
            CopyIn(i * TILE_LENGTH, TILE_LENGTH);
            Compute(TILE_LENGTH);
            CopyOut(i * TILE_LENGTH, TILE_LENGTH);
        }
        // 尾块（可能为空）
        uint32_t tailLen = this->blockLen - tileNum * TILE_LENGTH;
        if (tailLen > 0) {
            uint32_t computeLen = (tailLen + ALIGN_NUM - 1) / ALIGN_NUM * ALIGN_NUM; // 向上取 16 的整数倍
            CopyIn(tileNum * TILE_LENGTH, tailLen);      // 精确搬 tailLen 个有效元素
            Compute(computeLen);                         // 按对齐长度计算（补齐区为 dummy 数据）
            CopyOut(tileNum * TILE_LENGTH, tailLen);     // 只搬回有效元素
        }
    }

private:
    /**
     * 搬入：将本核内 offset 处 len 个有效元素从 GM 精确搬入 UB 队列。
     * 使用 DataCopyPad：blockLen 为有效字节数（无需 32B 对齐），补齐的 dummy 数据
     * 只存在于 UB 内，不会越界读 GM。
     */
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t len)
    {
        LocalTensor<DTYPE_X> xLocal = inQueueX.AllocTensor<DTYPE_X>();
        LocalTensor<DTYPE_Y> yLocal = inQueueY.AllocTensor<DTYPE_Y>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(len * sizeof(DTYPE_X)), 0, 0, 0};
        DataCopyPadExtParams<DTYPE_X> padX{false, 0, 0, 0};
        DataCopyPad(xLocal, xGm[offset], copyParams, padX);
        DataCopyPadExtParams<DTYPE_Y> padY{false, 0, 0, 0};
        DataCopyPad(yLocal, yGm[offset], copyParams, padY);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    /**
     * 计算：UB 内逐元素加法 z = x + y，长度为 len（元素个数，32B 的整数倍）。
     */
    __aicore__ inline void Compute(uint32_t len)
    {
        LocalTensor<DTYPE_X> xLocal = inQueueX.DeQue<DTYPE_X>();
        LocalTensor<DTYPE_Y> yLocal = inQueueY.DeQue<DTYPE_Y>();
        LocalTensor<DTYPE_Z> zLocal = outQueueZ.AllocTensor<DTYPE_Z>();
        Add(zLocal, xLocal, yLocal, static_cast<int64_t>(len));
        outQueueZ.EnQue<DTYPE_Z>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    /**
     * 搬出：将 UB 中 len 个有效元素精确搬回 GM（DataCopyPad 自动丢弃补齐的 dummy 数据）。
     */
    __aicore__ inline void CopyOut(uint32_t offset, uint32_t len)
    {
        LocalTensor<DTYPE_Z> zLocal = outQueueZ.DeQue<DTYPE_Z>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(len * sizeof(DTYPE_Z)), 0, 0, 0};
        DataCopyPad(zGm[offset], zLocal, copyParams);
        outQueueZ.FreeTensor(zLocal);
    }

    TPipe pipe;
    TQue<TPosition::VECIN, 1> inQueueX;
    TQue<TPosition::VECIN, 1> inQueueY;
    TQue<TPosition::VECOUT, 1> outQueueZ;
    GlobalTensor<DTYPE_X> xGm;
    GlobalTensor<DTYPE_Y> yGm;
    GlobalTensor<DTYPE_Z> zGm;
    uint32_t blockIdx;
    uint32_t blockLen;
    uint32_t offset;
};

extern "C" __global__ __aicore__ void add_custom(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z,
                                                 __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
    (void)workspace;
    InitSocState();

    REGISTER_TILING_DEFAULT(AddCustomTilingData); // 注册 TilingData 结构体类型
    GET_TILING_DATA(tilingData, tiling);          // 反序列化 tiling 参数为结构体实例

    KernelAddCustom<DTYPE_X, DTYPE_Y, DTYPE_Z> op;
    op.Init(x, y, z, tilingData);
    op.Process();

    PipeBarrier<PIPE_ALL>();
}

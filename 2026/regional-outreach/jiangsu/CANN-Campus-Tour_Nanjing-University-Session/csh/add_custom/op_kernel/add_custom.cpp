// AddCustom 核函数（Kernel）侧实现
// 功能：对两个 float16 输入张量 x、y 执行逐元素加法，输出 z = x + y（ND 格式）
// 设计：
//   1. 多核切分：Host 侧将一维展平数据按核切分为连续块（每核 lengthPerCore 个元素）；
//   2. 核内流水：每核内部按 tileLength 个元素一个 tile，做"搬入 -> 计算 -> 搬出"三级流水，
//      借助 MTE2（GM->UB）、V（向量计算）、MTE3（UB->GM）硬件单元异步重叠；
//   3. 尾块处理：每核最后一块可能不足 32B 对齐，使用 DataCopyPad 搬运，
//      计算时向上补到 8 的倍数（half 向量单位），搬出时只写回有效元素，保证不越界。
#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;  // 每个 Queue 的缓冲个数

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}

    // 初始化：注册各核的全局内存视图，分配 UB 队列缓冲
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                uint32_t totalLength, uint32_t lengthPerCore,
                                uint32_t tileLength, uint32_t tileNum)
    {
        this->totalLength = totalLength;
        this->lengthPerCore = lengthPerCore;
        this->tileLength = tileLength;
        this->tileNum = tileNum;

        // 全局内存以绝对偏移索引，各核自行计算自己的数据范围
        xGm.SetGlobalBuffer((__gm__ half *)x, totalLength);
        yGm.SetGlobalBuffer((__gm__ half *)y, totalLength);
        zGm.SetGlobalBuffer((__gm__ half *)z, totalLength);

        // 为搬入/搬出队列分配缓冲：每块 tileLength 个 half 元素（2 字节/个）
        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, tileLength * sizeof(half));
    }

    // 核心处理：本核数据 = [coreStart, coreStart + coreSize)，逐 tile 流水处理
    __aicore__ inline void Process()
    {
        uint32_t coreStart = this->lengthPerCore * GetBlockIdx();
        if (coreStart >= this->totalLength) {
            return;  // lengthPerCore 向上取整可能导致本核无数据，提前退出
        }
        uint32_t coreSize = this->totalLength - coreStart;
        if (coreSize > this->lengthPerCore) {
            coreSize = this->lengthPerCore;
        }

        uint32_t fullTiles = coreSize / this->tileLength;  // 完整 tile 数
        uint32_t tailLen = coreSize - fullTiles * this->tileLength;  // 尾部元素数（可能非 16 对齐）

        // 完整 tile：32B 对齐，使用 DataCopy
        for (uint32_t i = 0; i < fullTiles; ++i) {
            uint32_t offset = coreStart + i * this->tileLength;
            CopyIn(offset, this->tileLength, true);
            Compute(this->tileLength);
            CopyOut(offset, this->tileLength, true);
        }

        // 尾部 tile：可能非 32B 对齐，使用 DataCopyPad
        if (tailLen > 0) {
            uint32_t offset = coreStart + fullTiles * this->tileLength;
            CopyIn(offset, tailLen, false);
            // 向量计算要求元素个数为 8 的倍数：DataCopyPad 已将 UB 尾部补到 32B 对齐，
            // 向上补到 8 的倍数计算是安全的，CopyOut 只写回有效的 tailLen 个元素
            Compute(((tailLen + 7) / 8) * 8);
            CopyOut(offset, tailLen, false);
        }
    }

private:
    // 搬入：GM -> UB。aligned 为 true 时 len*2 为 32B 倍数，走 DataCopy，否则走 DataCopyPad
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t len, bool aligned)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        if (aligned) {
            DataCopy(xLocal, xGm[offset], len);
            DataCopy(yLocal, yGm[offset], len);
        } else {
            uint16_t blockCount = 1;
            DataCopyExtParams copyParams{blockCount, len * sizeof(half), 0, 0, 0};
            DataCopyPadExtParams padParams{false, 0, 0, 0};
            DataCopyPad(xLocal, xGm[offset], copyParams, padParams);
            DataCopyPad(yLocal, yGm[offset], copyParams, padParams);
        }
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    // 计算：z = x + y。len 必须为 8 的倍数（half 向量单位）
    __aicore__ inline void Compute(uint32_t len)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        Add(zLocal, xLocal, yLocal, len);

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    // 搬出：UB -> GM
    __aicore__ inline void CopyOut(uint32_t offset, uint32_t len, bool aligned)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        if (aligned) {
            DataCopy(zGm[offset], zLocal, len);
        } else {
            uint16_t blockCount = 1;
            DataCopyExtParams copyParams{blockCount, len * sizeof(half), 0, 0, 0};
            DataCopyPadExtParams padParams{false, 0, 0, 0};
            DataCopyPad(zGm[offset], zLocal, copyParams, padParams);
        }
        outQueueZ.FreeTensor(zLocal);
    }

    TPipe pipe;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueY;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueueZ;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    GlobalTensor<half> zGm;

    uint32_t totalLength = 0;
    uint32_t lengthPerCore = 0;
    uint32_t tileLength = 0;
    uint32_t tileNum = 0;
};

// 核函数入口：x、y 为输入，z 为输出（参数顺序：输入...、输出...、workspace、tiling）
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    InitSocState();

    REGISTER_TILING_DEFAULT(AddCustomTilingData);  // 注册 TilingData 结构体类型
    GET_TILING_DATA(tilingData, tiling);           // 反序列化 tiling 参数为结构体实例

    if (tilingData.totalLength == 0) {
        return;  // 空张量直接返回
    }

    KernelAddCustom op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.lengthPerCore,
            tilingData.tileLength, tilingData.tileNum);
    op.Process();

    PipeBarrier<PIPE_ALL>();
}

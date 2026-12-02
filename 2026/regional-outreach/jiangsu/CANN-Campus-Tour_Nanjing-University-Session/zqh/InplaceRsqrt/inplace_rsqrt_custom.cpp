// ============================================================================
// InplaceRsqrt 原位算子 (AscendC)
// 功能：原位计算 self = 1/sqrt(self)，覆盖输入张量
// shape：4维 [N1,N2,N3,N4]（ND 连续存储，kernel 侧按一维扁平处理）
// 数据类型：float16 (half)   Format：ND
// 实现：AscendC::Rsqrt 向量指令（vrsqrt），多核 + 双缓冲分块向量化，
//       结果直接写回 self 的同一块 GM 内存（原位覆盖），无标量循环
// ============================================================================
#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t ELE_PER_REPEAT = 128; // half下一次repeat处理128个元素(256B)，stride单位32B => 256/32=8
constexpr uint32_t TILE_ELE       = 8192; // 每轮tile处理元素数，必须为ELE_PER_REPEAT的倍数
constexpr uint32_t BUFFER_NUM     = 2;   // 双缓冲

struct InplaceRsqrtTiling {
    uint32_t totalLength; // 张量元素总数 = N1*N2*N3*N4
};
} // namespace

class KernelInplaceRsqrt {
public:
    __aicore__ inline KernelInplaceRsqrt() {}

    __aicore__ inline void Init(GM_ADDR xGm, uint32_t totalLength)
    {
        this->totalLength = totalLength;

        // 多核分片：前 (totalLength % blockNum) 个核心各多承担1个元素
        uint32_t blockNum = GetBlockNum();
        uint32_t blockIdx = GetBlockIdx();
        uint32_t perBlock = totalLength / blockNum;
        uint32_t extra = totalLength % blockNum;
        this->start = blockIdx * perBlock + (blockIdx < extra ? blockIdx : extra);
        this->length = perBlock + (blockIdx < extra ? 1 : 0);

        xGM.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(xGm), totalLength);

        pipe.InitBuffer(inQueue, BUFFER_NUM, TILE_ELE * sizeof(half));
        pipe.InitBuffer(outQueue, BUFFER_NUM, TILE_ELE * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        uint32_t offset = 0;
        uint32_t remaining = length;
        while (remaining > 0) {
            uint32_t cur = remaining > TILE_ELE ? TILE_ELE : remaining;
            CopyIn(offset, cur);
            Compute(cur);
            CopyOut(offset, cur);
            offset += cur;
            remaining -= cur;
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t len)
    {
        LocalTensor<half> xLocal = inQueue.AllocTensor<half>();
        DataCopyExtParams copyParams{1, len * sizeof(half), 0, 0, 0};
        // 尾块不足32B时由硬件补齐到UB
        DataCopyPadExtParams<half> padParams{true, 0, 0, 0};
        DataCopyPad(xLocal, xGM[offset], copyParams, padParams);
        inQueue.EnQue(xLocal);
    }

    __aicore__ inline void Compute(uint32_t len)
    {
        LocalTensor<half> xLocal = inQueue.DeQue<half>();
        LocalTensor<half> yLocal = outQueue.AllocTensor<half>();

        const uint64_t mask = 0xFFFFFFFFFFFFFFFFULL; // half: 低64bit掩码覆盖128个元素
        RepeatParams rp;
        rp.dstRepStride = 8;  // 8 * 32B = 256B
        rp.srcRepStride = 8;
        rp.dstStride0 = 1;
        rp.srcStride0 = 1;

        uint32_t reps = len / ELE_PER_REPEAT;
        uint32_t tail = len % ELE_PER_REPEAT;
        if (reps > 0) {
            // 批量向量化 vrsqrt：一次调用做 reps 个 repeat
            Rsqrt(yLocal, xLocal, mask, reps, rp);
        }
        if (tail > 0) {
            // 尾部不足一个repeat：UB按TILE_ELE(128倍数)分配，满mask算一个repeat，
            // 多算部分仅是UB内填充值，回写时只写回len个元素
            Rsqrt(yLocal[reps * ELE_PER_REPEAT], xLocal[reps * ELE_PER_REPEAT], mask, 1, rp);
        }
        outQueue.EnQue<half>(yLocal);
        inQueue.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t len)
    {
        LocalTensor<half> yLocal = outQueue.DeQue<half>();
        DataCopyExtParams copyParams{1, len * sizeof(half), 0, 0, 0};
        DataCopyPad(xGM[offset], yLocal, copyParams); // 原位写回 self
        outQueue.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    GlobalTensor<half> xGM;
    uint32_t totalLength = 0;
    uint32_t start = 0;
    uint32_t length = 0;
};

// ---------------------------------------------------------------------------
// 核函数入口：x 为输入/输出同一块内存（原位）
// tiling 指向的 GM 中为 InplaceRsqrtTiling{totalLength}
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void inplace_rsqrt_custom(GM_ADDR x, GM_ADDR tiling)
{
    const InplaceRsqrtTiling *t = reinterpret_cast<const InplaceRsqrtTiling *>(tiling);

    KernelInplaceRsqrt op;
    op.Init(x, t->totalLength);
    op.Process();
}

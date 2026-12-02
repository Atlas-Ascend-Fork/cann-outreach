/**
 * @file atanh.cpp
 * @brief AtanhCustom 算子 Kernel 侧实现（Ascend C）。
 *
 * 计算逻辑：y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))，逐元素运算。
 *
 * 实现要点：
 *   1. 每个 AI Core 处理总量的一段，除不尽时向上取整，多余的核直接返回；
 *   2. 核内数据再切成 tileNum * BUFFER_NUM 块，配合 TQue 双缓冲做搬运与计算流水；
 *   3. 搬运使用 DataCopyPad，支持长度不对齐、最后一块不满的尾块场景；
 *   4. 输入定义域为 |x| < 1，超出该域时结果无数学意义（ln 参数为负/零）。
 */
#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr int32_t BUFFER_NUM = 2;    // 每个队列 2 块 buffer，实现双缓冲
constexpr uint32_t ALIGN_ELEM = 16;  // tile 长度按 16 元素对齐（float16 为 32B）
constexpr half HALF_ONE = 1.0h;      // half 字面量 1.0
constexpr half HALF_HALF = 0.5h;     // half 字面量 0.5
} // namespace

class KernelAtanh {
public:
    __aicore__ inline KernelAtanh() {}

    /**
     * @brief 初始化全局内存视图与 UB 上的队列。
     * @param totalLength 元素总数
     * @param tileNum     每个核内的分块个数（Block 侧 Tiling 下发）
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t totalLength, uint32_t tileNum)
    {
        const uint32_t blockNum = GetBlockNum();
        ASSERT(blockNum != 0 && "block num can not be zero!");
        ASSERT(tileNum != 0 && "tile num can not be zero!");

        // 每个核负责的元素个数，除不尽时向上取整
        this->blockLength = (totalLength + blockNum - 1) / blockNum;
        this->tileNum = tileNum;

        if (this->blockLength == 0) {
            // 数据量比核数还少，本核没有任务，只需给出合法的 buffer 大小
            this->tileLength = ALIGN_ELEM;
        } else {
            // 核内切块，向上取整后再按 ALIGN_ELEM 对齐，保证 UB 地址 32B 对齐
            uint32_t len = (this->blockLength + tileNum * BUFFER_NUM - 1) / (tileNum * BUFFER_NUM);
            this->tileLength = (len + ALIGN_ELEM - 1) / ALIGN_ELEM * ALIGN_ELEM;
        }

        // 按核号偏移到本核负责的数据段
        if (this->blockLength != 0) {
            const uint64_t offset = static_cast<uint64_t>(this->blockLength) * GetBlockIdx();
            xGm.SetGlobalBuffer((__gm__ DTYPE_X *)x + offset, this->blockLength);
            yGm.SetGlobalBuffer((__gm__ DTYPE_Y *)y + offset, this->blockLength);
        }

        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(DTYPE_X));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileLength * sizeof(DTYPE_Y));
        // 中间变量 (1 + x) / (1 - x)，复用输出队列的空间需要独立 buffer
        pipe.InitBuffer(tmpBuf1, this->tileLength * sizeof(DTYPE_Y));
        pipe.InitBuffer(tmpBuf2, this->tileLength * sizeof(DTYPE_Y));
    }

    __aicore__ inline void Process()
    {
        if (this->blockLength == 0) {
            return;
        }
        const uint32_t loopCount = this->tileNum * BUFFER_NUM;
        for (uint32_t i = 0; i < loopCount; ++i) {
            const uint32_t begin = i * this->tileLength;
            if (begin >= this->blockLength) {
                break;
            }
            // 最后一块可能不满 tileLength
            const uint32_t remain = this->blockLength - begin;
            const uint32_t curLength = (remain < this->tileLength) ? remain : this->tileLength;
            CopyIn(begin, curLength);
            Compute(curLength);
            CopyOut(begin, curLength);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t begin, uint32_t curLength)
    {
        LocalTensor<DTYPE_X> xLocal = inQueueX.AllocTensor<DTYPE_X>();

        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(curLength * sizeof(DTYPE_X));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPadExtParams<DTYPE_X> padX = {false, 0, 0, 0};
        DataCopyPad(xLocal, xGm[begin], copyParams, padX);

        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(uint32_t curLength)
    {
        LocalTensor<DTYPE_X> xLocal = inQueueX.DeQue<DTYPE_X>();
        LocalTensor<DTYPE_Y> yLocal = outQueueY.AllocTensor<DTYPE_Y>();

        LocalTensor<DTYPE_Y> num = tmpBuf1.Get<DTYPE_Y>();  // 存放 1 + x
        LocalTensor<DTYPE_Y> den = tmpBuf2.Get<DTYPE_Y>();  // 存放 1 - x

        const int32_t len = static_cast<int32_t>(curLength);

        // num = 1 + x, den = 1 - x
        Adds(num, xLocal, HALF_ONE, len);
        Adds(den, xLocal, -HALF_ONE, len);
        // ratio = num / den = (1 + x) / (1 - x)
        Div(yLocal, num, den, len);
        // ln(ratio)
        Ln(yLocal, yLocal, len);
        // y = 0.5 * ln(ratio)
        Muls(yLocal, yLocal, HALF_HALF, len);

        outQueueY.EnQue<DTYPE_Y>(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(uint32_t begin, uint32_t curLength)
    {
        LocalTensor<DTYPE_Y> yLocal = outQueueY.DeQue<DTYPE_Y>();

        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(curLength * sizeof(DTYPE_Y));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(yGm[begin], yLocal, copyParams);

        outQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueueY;
    TBuf<TPosition::VECCALC> tmpBuf1;
    TBuf<TPosition::VECCALC> tmpBuf2;
    GlobalTensor<DTYPE_X> xGm;
    GlobalTensor<DTYPE_Y> yGm;
    uint32_t blockLength = 0;  // 本核负责的元素个数
    uint32_t tileNum = 1;      // 核内分块数
    uint32_t tileLength = 0;   // 单块元素个数（已对齐）
};

/**
 * @brief Kernel 入口。函数名 atanh 与算子类型 AtanhCustom 一一对应。
 * @param workspace 框架预留的工作空间，本算子不使用
 * @param tiling    Tiling 数据，结构与 op_host/atanh_tiling.h 一致
 */
extern "C" __global__ __aicore__ void atanh(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);
    KernelAtanh op;
    op.Init(x, y, tilingData.totalLength, tilingData.tileNum);
    op.Process();
}

/**
 * @file    add_custom.cpp
 * @brief   add_custom 算子 Kernel 侧实现（Ascend C）
 *
 * 算子定义: z = x + y（逐元素加法）
 *   - 输入: x, y —— 2 维张量 [N2, N1], dtype=float16, format=ND
 *   - 输出: z    —— 2 维张量 [N2, N1], dtype=float16, format=ND
 *
 * 多核调度: 总数据按 AI Core 数（GetBlockNum）向上取整均分，
 * 每个核处理 [coreIdx * perCore, min(coreIdx * perCore + perCore, totalLength))
 * 区间，末尾核处理余数，保证任意元素数下均无遗漏、无越界。
 *
 * 数据通路: GM --DataCopy--> UB(VECIN) --Add(向量计算)--> UB(VECOUT) --DataCopy--> GM
 */

#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

// 单轮搬运处理元素数（float16: 16384 元素 = 32KB；x/y/z 共 3 个缓冲 = 96KB，小于 910B UB 容量）
constexpr uint32_t BLOCK_LEN = 16384;

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}

    /**
     * @brief 初始化 GM 指针与 UB 缓冲
     * @param x GM 中输入张量 x 的地址
     * @param y GM 中输入张量 y 的地址
     * @param z GM 中输出张量 z 的地址
     * @param totalLength 总元素数（N2 * N1）
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength)
    {
        this->totalLength_ = totalLength;

        xGm_.SetGlobalBuffer((__gm__ half *)x);
        yGm_.SetGlobalBuffer((__gm__ half *)y);
        zGm_.SetGlobalBuffer((__gm__ half *)z);

        const uint32_t bufferBytes = BLOCK_LEN * sizeof(half);
        pipe_.InitBuffer(inQueueX_, 1, bufferBytes);
        pipe_.InitBuffer(inQueueY_, 1, bufferBytes);
        pipe_.InitBuffer(outQueueZ_, 1, bufferBytes);
    }

    /**
     * @brief 本核任务切分与执行
     *
     * 按核数均分（向上取整），核内每轮搬运 BLOCK_LEN 个元素（末轮取余数）。
     */
    __aicore__ inline void Process()
    {
        const uint32_t coreNum = GetBlockNum();
        const uint32_t coreIdx = GetBlockIdx();

        const uint32_t perCore = (totalLength_ + coreNum - 1) / coreNum;  // 向上取整均分
        const uint32_t start = coreIdx * perCore;
        if (start >= totalLength_) {
            return;  // 元素总数小于核数时，多余核不参与计算
        }
        const uint32_t end = (start + perCore > totalLength_) ? totalLength_ : (start + perCore);

        for (uint32_t offset = start; offset < end;) {
            const uint32_t curLen = (end - offset > BLOCK_LEN) ? BLOCK_LEN : (end - offset);
            DataIn(offset, curLen);
            Compute(curLen);
            DataOut(offset, curLen);
            offset += curLen;
        }
    }

private:
    // GM -> UB: 搬运 x、y
    __aicore__ inline void DataIn(uint32_t offset, uint32_t len)
    {
        LocalTensor<half> xLocal = inQueueX_.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY_.AllocTensor<half>();
        DataCopy(xLocal, xGm_[offset], len);
        DataCopy(yLocal, yGm_[offset], len);
        inQueueX_.EnQue(xLocal);
        inQueueY_.EnQue(yLocal);
    }

    // UB 向量单元: z = x + y
    __aicore__ inline void Compute(uint32_t len)
    {
        LocalTensor<half> xLocal = inQueueX_.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY_.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ_.AllocTensor<half>();

        Add(zLocal, xLocal, yLocal, len);

        outQueueZ_.EnQue(zLocal);
        inQueueX_.FreeTensor(xLocal);
        inQueueY_.FreeTensor(yLocal);
    }

    // UB -> GM: 回写 z
    __aicore__ inline void DataOut(uint32_t offset, uint32_t len)
    {
        LocalTensor<half> zLocal = outQueueZ_.DeQue<half>();
        DataCopy(zGm_[offset], zLocal, len);
        outQueueZ_.FreeTensor(zLocal);
    }

    TPipe pipe_;
    TQue<TPosition::VECIN, 1> inQueueX_;
    TQue<TPosition::VECIN, 1> inQueueY_;
    TQue<TPosition::VECOUT, 1> outQueueZ_;
    GlobalTensor<half> xGm_;
    GlobalTensor<half> yGm_;
    GlobalTensor<half> zGm_;
    uint32_t totalLength_;
};

/**
 * @brief add_custom 算子 Kernel 入口函数
 *
 * 参数顺序: 输入、输出、workspace、tiling
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);

    KernelAddCustom op;
    op.Init(x, y, z, tilingData.totalLength);
    op.Process();
}

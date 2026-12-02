/**
 * @file inplace_rsqrt.cpp
 *
 * InplaceRsqrt Kernel 侧实现 (Ascend C, 纯向量核)
 *
 * 功能     : y = 1/sqrt(x), 原位语义(x 与 y 同址时即覆盖输入张量)
 * shape    : 4 维 [N4, N3, N2, N1], ND 格式(内存连续), 计算只依赖总元素数
 * 数据类型 : float16 (half)
 * 计算     : AscendC::Rsqrt (vrsqrt 等效向量指令), 批量向量化, 无标量循环
 *
 * 原位实现原理:
 *   向量指令要求 src/dst 不得同址(通用地址重叠约束), 因此流程为:
 *   x(GM) -> self(VECIN) -> Rsqrt(tmp, VECCALC) -> tmp 写回 y(GM)
 *   x 与 y 同址时, 每块 GM 写回发生在该块读取完成之后, 且各块区域互不重叠,
 *   原位覆盖安全。
 *
 * 前提条件:
 *   1. totalNum = N4*N3*N2*N1 为 128 的整数倍(即字节数为 256B 倍数,
 *      满足 DataCopy 的 GM 地址对齐与拷贝长度对齐约束);
 *      Host 侧 Tiling 已做校验, 不满足时返回 GRAPH_FAILED。
 *   2. Rsqrt 对 half 输入最大误差 1ulp(不满足双千分之一误差要求);
 *      高精度场景改用 Sqrt + Reciprocal 两遍向量实现(见 Exec 注释)。
 */
#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;               // VECIN 双缓冲: DMA 与向量单元流水重叠
constexpr uint32_t BLOCK_LEN = 256;             // 每块元素数(512B)
constexpr uint32_t UNIT = 128;                  // 核间切分单位(256B, GM 地址对齐要求)

// ---------------------------------------------------------------------------
// 原位核心: 对 LocalTensor self 计算 Rsqrt 到 tmp 缓冲, 返回 tmp 供写回 GM
// len 为本次块元素数(满块 = BLOCK_LEN, 尾块为 UNIT 的倍数)
// ---------------------------------------------------------------------------
class InplaceRsqrtCompute {
public:
    __aicore__ inline void Init(TPipe &pipe)
    {
        // tmp 只需覆盖一个块(512B)。
        // 注意: 不能按核分片总长分配 —— 大张量下单核分片可能远超 L1 容量。
        pipe.InitBuffer(tmpBuf, BLOCK_LEN * sizeof(DTYPE_Y));
    }

    __aicore__ inline LocalTensor<DTYPE_Y> Exec(LocalTensor<DTYPE_X> &self, uint32_t len)
    {
        LocalTensor<DTYPE_Y> tmp = tmpBuf.Get<DTYPE_Y>();

        // 向量指令批量计算 1/sqrt(x): 向量单元内部按 256B 迭代, 无标量循环
        Rsqrt(tmp, self, len);

        // 高精度替代(双千分之一): 两遍向量运算, 复用同一对缓冲
        // Sqrt(tmp, self, len);
        // Reciprocal(self, tmp, len);

        return tmp;
    }

private:
    TBuf<QuePosition::VECCALC> tmpBuf;
};

// ---------------------------------------------------------------------------
// Kernel 入口类: x(GM) -> self -> 原位计算 -> 写回 y(GM)
// ---------------------------------------------------------------------------
class KernelInplaceRsqrt {
public:
    __aicore__ inline KernelInplaceRsqrt() {}

    __aicore__ inline void Init(GM_ADDR x_gm, GM_ADDR y_gm, uint32_t totalNum)
    {
        // 核间均衡切分: 以 UNIT(256B) 为单位分发, 保证每核起始 GM 地址 256B 对齐
        uint32_t coreIdx = GetBlockIdx();
        uint32_t coreNum = GetBlockNum();
        uint32_t totalUnits = totalNum / UNIT;
        uint32_t baseUnits = totalUnits / coreNum;
        uint32_t remainder = totalUnits % coreNum;
        uint32_t baseOffUnits = coreIdx * baseUnits + (coreIdx < remainder ? coreIdx : remainder);

        this->tileLen = (baseUnits + (coreIdx < remainder ? 1 : 0)) * UNIT;

        xGm.SetGlobalBuffer((__gm__ DTYPE_X *)x_gm + baseOffUnits * UNIT, tileLen);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y *)y_gm + baseOffUnits * UNIT, tileLen);
        pipe.InitBuffer(inQueueX, BUFFER_NUM, BLOCK_LEN * sizeof(DTYPE_X));
        compute.Init(pipe);
    }

    __aicore__ inline void Process()
    {
        if (tileLen == 0) {
            return;
        }
        uint32_t nFull = tileLen / BLOCK_LEN;
        uint32_t totalBlocks = nFull + (tileLen % BLOCK_LEN > 0 ? 1 : 0);

        // 预取首块; 每轮先发起下一块 DMA, 与当前块向量计算重叠(双缓冲)
        CopyIn(0, BlockLen(0));
        for (uint32_t k = 0; k < totalBlocks; k++) {
            uint32_t curLen = BlockLen(k);
            if (k + 1 < totalBlocks) {
                CopyIn(k + 1, BlockLen(k + 1));
            }

            LocalTensor<DTYPE_X> self = inQueueX.DeQue<DTYPE_X>();
            LocalTensor<DTYPE_Y> tmp = compute.Exec(self, curLen);

            // 原位写回: 计算结果直接覆盖 y 的 GM 区域(x==y 时即输入张量)
            DataCopy(yGm[k * BLOCK_LEN], tmp, curLen);
            inQueueX.FreeTensor(self);
        }
    }

private:
    __aicore__ inline uint32_t BlockLen(uint32_t k) const
    {
        uint32_t nFull = tileLen / BLOCK_LEN;
        return (k < nFull) ? BLOCK_LEN : (tileLen % BLOCK_LEN);
    }

    __aicore__ inline void CopyIn(uint32_t k, uint32_t len)
    {
        LocalTensor<DTYPE_X> self = inQueueX.AllocTensor<DTYPE_X>();
        DataCopy(self, xGm[k * BLOCK_LEN], len);
        inQueueX.EnQue(self);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    InplaceRsqrtCompute compute;

    GlobalTensor<DTYPE_X> xGm;
    GlobalTensor<DTYPE_Y> yGm;
    uint32_t tileLen = 0;
};

// ---------------------------------------------------------------------------
// Kernel 入口: 参数顺序固定为 输入, 输出, workspace, tiling
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void inplace_rsqrt(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    KernelInplaceRsqrt op;
    op.Init(x, y, tiling_data.totalNum);
    op.Process();
}

#ifndef ASCENDC_CPU_DEBUG
// kernel 直调 host 侧封装
void inplace_rsqrt_do(uint32_t blockDim, void *l2ctrl, void *stream, uint8_t *x, uint8_t *y,
                      uint8_t *workspace, uint8_t *tiling)
{
    inplace_rsqrt<<<blockDim, l2ctrl, stream>>>(x, y, workspace, tiling);
}
#endif

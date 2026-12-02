/*
 * @file  inplace_rsqrt.cpp
 * @brief InplaceRsqrt 原位算子（AscendC kernel 侧）
 *
 * 功能：对输入张量按元素计算 y = 1/sqrt(x)，结果写回原输入内存（原位覆盖）。
 * 数据类型：float16 (half)；Format：ND；Shape：任意 4 维 [N4, N3, N2, N1]。
 *
 * 实现：使用 AscendC 高阶向量 API Rsqrt（底层对应 vrsqrt 向量指令），
 *       GM -> UB -> Rsqrt -> UB -> GM（同一 GM 地址，直接覆盖输入），
 *       双缓冲流水 + 分块循环，全程向量化，无标量循环。
 */
#include "kernel_operator.h"
#include "inplace_rsqrt_tiling.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;  // 双缓冲深度

class KernelInplaceRsqrt {
public:
    __aicore__ inline KernelInplaceRsqrt() {}

    __aicore__ inline void Init(GM_ADDR self, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
    {
        GET_TILING_DATA(tilingData, tiling);
        totalLength_ = tilingData.totalLength;
        blockLength_ = tilingData.blockLength;
        tileLength_ = tilingData.tileLength;
        tileNum_ = tilingData.tileNum;

        // 原位算子：只使用输入 self 的 GM 地址，读和写都落在同一块内存上。
        // out 由框架传入，原位语义下与 self 指向同一地址，此处不再单独使用。
        selfGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(self));
        (void)out;
        (void)workspace;

        // UB 缓冲区按对齐后的块长申请
        pipe_.InitBuffer(inQueue_, BUFFER_NUM, tileLength_ * sizeof(half));
        pipe_.InitBuffer(outQueue_, BUFFER_NUM, tileLength_ * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        uint32_t blockIdx = GetBlockIdx();
        uint32_t start = blockIdx * blockLength_;
        if (start >= totalLength_) {
            return;  // 本核无有效数据
        }
        // 本核实际需要处理的元素数（防止最后一块越界）
        uint32_t realLength = (totalLength_ - start) < blockLength_ ? (totalLength_ - start) : blockLength_;

        for (uint32_t i = 0; i < tileNum_; ++i) {
            uint32_t offset = i * tileLength_;
            if (offset >= realLength) {
                break;
            }
            uint32_t len = (tileLength_ < (realLength - offset)) ? tileLength_ : (realLength - offset);
            CopyIn(offset, len);
            Compute(len);
            CopyOut(offset, len);
        }
    }

private:
    // GM -> UB
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t len)
    {
        LocalTensor<half> selfUb = inQueue_.AllocTensor<half>();
        // 尾块长度可能不是 32B 对齐，使用 DataCopyPad 保证不越界读写
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(len * sizeof(half)), 0, 0, 0};
        DataCopyPadExtParams<half> padParams{false, 0, 0, 0};
        DataCopyPad(selfUb, selfGm_[offset], copyParams, padParams);
        inQueue_.EnQue(selfUb);
    }

    // 向量计算：y = 1/sqrt(x)，Rsqrt 底层即 vrsqrt 向量指令，批量向量化完成
    __aicore__ inline void Compute(uint32_t len)
    {
        LocalTensor<half> selfUb = inQueue_.DeQue<half>();
        LocalTensor<half> yUb = outQueue_.AllocTensor<half>();
        Rsqrt(yUb, selfUb, len);
        outQueue_.EnQue<half>(yUb);
        inQueue_.FreeTensor(selfUb);
    }

    // UB -> GM（写回原输入地址，实现原位覆盖）
    __aicore__ inline void CopyOut(uint32_t offset, uint32_t len)
    {
        LocalTensor<half> yUb = outQueue_.DeQue<half>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(len * sizeof(half)), 0, 0, 0};
        DataCopyPad(selfGm_[offset], yUb, copyParams);
        outQueue_.FreeTensor(yUb);
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue_;
    GlobalTensor<half> selfGm_;

    uint32_t totalLength_ = 0;
    uint32_t blockLength_ = 0;
    uint32_t tileLength_ = 0;
    uint32_t tileNum_ = 0;
};

// 算子入口：self 为输入（同时被原位覆盖），workspace/tiling 由框架传入
extern "C" __global__ __aicore__ void inplace_rsqrt(GM_ADDR self, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    KernelInplaceRsqrt op;
    op.Init(self, out, workspace, tiling);
    if (ASCEND_IS_AICORE) {  // 仅 AICORE 执行（dump/调试时保持行为一致）
        op.Process();
    }
}

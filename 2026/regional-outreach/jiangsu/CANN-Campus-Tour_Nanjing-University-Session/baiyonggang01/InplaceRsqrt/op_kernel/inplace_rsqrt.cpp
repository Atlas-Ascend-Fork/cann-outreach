/*
 * InplaceRsqrt 算子 Kernel 侧实现
 * 功能: 原位计算 out = 1 / sqrt(self)，并覆盖输入张量 self 的内存
 * 数据类型: float16 (half)，数据格式: ND
 * 使用 AscendC 高阶向量接口 Rsqrt 批量向量化计算，无标量循环
 */
#include "kernel_operator.h"
#include "inplace_rsqrt_tiling.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2; // 双缓冲

class KernelInplaceRsqrt {
public:
    __aicore__ inline KernelInplaceRsqrt() {}

    __aicore__ inline void Init(GM_ADDR self, const InplaceRsqrtTilingData *tilingData)
    {
        ASSERT(tilingData != nullptr);
        totalNum = tilingData->totalNum;
        blockLength = tilingData->blockLength;
        tileNum = tilingData->tileNum;
        tileLength = tilingData->tileLength;
        lastTileLength = tilingData->lastTileLength;

        // 本核处理的数据起始偏移（元素个数）
        blockOffset = GetBlockIdx() * blockLength;

        // 原位算子: 输入与输出共享同一份 GM 内存
        selfGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(self + blockOffset * sizeof(half)), blockLength);

        pipe.InitBuffer(inQueue, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(outQueue, BUFFER_NUM, tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        for (int32_t i = 0; i < static_cast<int32_t>(tileNum); i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline uint32_t CalTileLength(int32_t idx) const
    {
        return (idx == static_cast<int32_t>(tileNum) - 1) ? lastTileLength : tileLength;
    }

    __aicore__ inline void CopyIn(int32_t progress)
    {
        LocalTensor<half> selfLocal = inQueue.AllocTensor<half>();
        uint32_t curTileLength = CalTileLength(progress);
        DataCopy(selfLocal, selfGm[progress * tileLength], curTileLength * sizeof(half));
        inQueue.EnQue(selfLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> selfLocal = inQueue.DeQue<half>();
        LocalTensor<half> outLocal = outQueue.AllocTensor<half>();

        uint32_t curTileLength = CalTileLength(progress);
        // 高阶向量指令: out = 1 / sqrt(x)，批量向量化，避免标量循环
        // 等价于 vrsqrt 半精度向量指令
        Rsqrt(outLocal, selfLocal, curTileLength);

        outQueue.EnQue<half>(outLocal);
        inQueue.FreeTensor(selfLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> outLocal = outQueue.DeQue<half>();
        uint32_t curTileLength = CalTileLength(progress);
        // 直接写回 self 的原内存，完成原位覆盖
        DataCopy(selfGm[progress * tileLength], outLocal, curTileLength * sizeof(half));
        outQueue.FreeTensor(outLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    GlobalTensor<half> selfGm;

    uint32_t totalNum = 0;
    uint32_t blockLength = 0;
    uint32_t blockOffset = 0;
    uint32_t tileNum = 0;
    uint32_t tileLength = 0;
    uint32_t lastTileLength = 0;
};

extern "C" __global__ __aicore__ void inplace_rsqrt(GM_ADDR self, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelInplaceRsqrt op;
    op.Init(self, &tilingData);
    if (GetBlockIdx() * tilingData.blockLength < tilingData.totalNum) {
        op.Process();
    }
}

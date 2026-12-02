// Kernel侧核函数实现：self = 1 / sqrt(self)（原地覆盖输入）
#include "kernel_operator.h"

#include "inplace_rsqrt_tiling.h"
#include "tiling_key_inplace_rsqrt.h"

constexpr int32_t BUFFER_NUM = 2;          // 每个队列的 Buffer 个数（双缓冲，搬运与计算重叠）
constexpr int32_t TILE_BYTES = 16 * 1024;  // 单个 Tile 占用的 UB 字节数（16KB）

/**
 * InplaceRsqrt Kernel：y = 1 / sqrt(x)
 * 1. 4 维 shape 在 UB 中按一维连续处理，元素级算子不关心维度；
 * 2. 按核切分 + Tile 循环，最后一块可能不满 32B，统一用 DataCopyPad 搬运；
 * 3. 计算使用向量指令 Rsqrt（对应 vrsqrt），批量向量化，无标量循环；
 * 4. 结果写回输入 self 的显存（原地），若框架另外分配了 out buffer 再补一份。
 */
template <class DT_X>
class KernelInplaceRsqrt {
public:
    __aicore__ inline KernelInplaceRsqrt() {}

    __aicore__ inline void Init(GM_ADDR self, GM_ADDR out, uint32_t totalLength, uint32_t tileLength)
    {
        const uint32_t blockNum = AscendC::GetBlockNum();
        const uint32_t blockIdx = AscendC::GetBlockIdx();

        // 按核均分元素，除不尽的余数全部交给最后一个核，保证不重不漏
        this->coreLength = totalLength / blockNum;
        this->coreOffset = this->coreLength * blockIdx;
        if (blockIdx == blockNum - 1) {
            this->coreLength += totalLength % blockNum;
        }
        this->tileLength = tileLength;

        // 输入与输出分别记录原始地址指针，用于判断是否真的是同一块显存
        this->selfPtr = (__gm__ DT_X *)self;
        this->outPtr = (__gm__ DT_X *)out;
        selfGm.SetGlobalBuffer(this->selfPtr + this->coreOffset, this->coreLength);
        outGm.SetGlobalBuffer(this->outPtr + this->coreOffset, this->coreLength);

        pipe.InitBuffer(inQueueSelf, BUFFER_NUM, TILE_BYTES);
        pipe.InitBuffer(outQueueRes, BUFFER_NUM, TILE_BYTES);
    }

    __aicore__ inline void Process()
    {
        if (this->coreLength == 0) {
            return;
        }
        // 本核需要处理的 Tile 个数（向上取整，最后一块可能不满）
        const uint32_t loopCount = (this->coreLength + this->tileLength - 1) / this->tileLength;
        for (uint32_t i = 0; i < loopCount; ++i) {
            const uint32_t offset = i * this->tileLength;
            const uint32_t remain = this->coreLength - offset;
            const uint32_t curLength = remain < this->tileLength ? remain : this->tileLength;
            CopyIn(offset, curLength);
            Compute(curLength);
            CopyOut(offset, curLength);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t length)
    {
        AscendC::LocalTensor<DT_X> selfLocal = inQueueSelf.AllocTensor<DT_X>();
        // DataCopyPad 支持非 32B 对齐的尾块搬运
        AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(length * sizeof(DT_X)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<DT_X> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(selfLocal, selfGm[offset], copyParams, padParams);
        inQueueSelf.EnQue(selfLocal);
    }

    __aicore__ inline void Compute(uint32_t length)
    {
        AscendC::LocalTensor<DT_X> selfLocal = inQueueSelf.DeQue<DT_X>();
        AscendC::LocalTensor<DT_X> resLocal = outQueueRes.AllocTensor<DT_X>();
        // 向量倒数平方根指令（vrsqrt）：res = 1 / sqrt(self)
        // 若当前 CANN 版本没有 Rsqrt 接口，可等价替换为：
        //   AscendC::Sqrt(resLocal, selfLocal, length);
        //   AscendC::Reciprocal(resLocal, resLocal, length);
        AscendC::Rsqrt(resLocal, selfLocal, length);
        outQueueRes.EnQue<DT_X>(resLocal);
        inQueueSelf.FreeTensor(selfLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t length)
    {
        AscendC::LocalTensor<DT_X> resLocal = outQueueRes.DeQue<DT_X>();
        AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(length * sizeof(DT_X)), 0, 0, 0};
        // 原地语义：结果直接写回输入 self 的显存
        AscendC::DataCopyPad(selfGm[offset], resLocal, copyParams);
        // 兼容框架分配独立输出 buffer 的调用方式：只有地址不同才补写 out
        if (this->outPtr != this->selfPtr) {
            AscendC::DataCopyPad(outGm[offset], resLocal, copyParams);
        }
        outQueueRes.FreeTensor(resLocal);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueSelf;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueRes;
    AscendC::GlobalTensor<DT_X> selfGm;
    AscendC::GlobalTensor<DT_X> outGm;
    __gm__ DT_X *selfPtr;
    __gm__ DT_X *outPtr;
    uint32_t coreLength;  // 本核负责的元素个数
    uint32_t coreOffset;  // 本核在整块数据中的起始偏移
    uint32_t tileLength;  // 单个 Tile 的元素个数
};

template <typename DT_X>
__global__ __aicore__ void inplace_rsqrt(GM_ADDR self, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(InplaceRsqrtTilingData);
    GET_TILING_DATA_WITH_STRUCT(InplaceRsqrtTilingData, tiling_data, tiling);
    KernelInplaceRsqrt<DT_X> op;
    op.Init(self, out, tiling_data.totalLength, tiling_data.tileLength);
    op.Process();
}

/*
 * atanh_custom.cpp
 *
 * atanh 算子核函数（kernel 侧）
 *   公式: atanh(x) = 0.5 * (ln(1+x) - ln(1-x))
 *   输入 x / 输出 y: float16, Format=ND, 4维 shape [N4, N3, N2, N1]
 *   中间量在 fp32 域计算，最后收窄回 fp16，避免 fp16 下对数运算的精度损失
 */

#include "kernel_operator.h"
#include "atanh_custom_tiling.h"

constexpr int32_t BUFFER_NUM = 2;   // 每个 queue 的双缓冲个数
constexpr int32_t ALIGN_SIZE = 16;  // 矢量计算 32B 对齐: 32B / sizeof(half) = 16 个元素

class KernelAtanh {
public:
    __aicore__ inline KernelAtanh() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t totalLength, uint32_t tileNum)
    {
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        ASSERT(tileNum != 0 && "tile num can not be zero!");
        this->tileNum = tileNum;

        // 多核切分: totalLength 均分给 GetBlockNum() 个核，余数逐元素分给前几个核
        uint32_t blockNum = AscendC::GetBlockNum();
        uint32_t blockIdx = AscendC::GetBlockIdx();
        uint32_t base = totalLength / blockNum;
        uint32_t remainder = totalLength % blockNum;
        this->blockOffset = blockIdx * base + (blockIdx < remainder ? blockIdx : remainder);
        this->blockLength = base + (blockIdx < remainder ? 1 : 0);

        // tile 切分: tile 长度对齐 32B（fp16 即 16 个元素），每核余数走 tail 路径
        uint32_t loopCount = this->tileNum * BUFFER_NUM;
        if (this->blockLength > loopCount * (uint32_t)ALIGN_SIZE) {
            this->tileLength = this->blockLength / loopCount / (uint32_t)ALIGN_SIZE * (uint32_t)ALIGN_SIZE;
            this->loopCount = loopCount;
            this->tailLength = this->blockLength - loopCount * this->tileLength;
        } else {
            // 整块放不下一个对齐 tile 时，整块按 tail 处理
            this->tileLength = 0;
            this->loopCount = 0;
            this->tailLength = this->blockLength;
        }

        xGm.SetGlobalBuffer((__gm__ half *)x + this->blockOffset, this->blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + this->blockOffset, this->blockLength);

        // 缓冲长度取 max(tileLength, tail 上界)，保证 tail 数据与中间量放得下
        uint32_t maxTailLen = (this->loopCount > 0) ?
            this->loopCount * (uint32_t)(ALIGN_SIZE + 1) : this->blockLength;
        uint32_t bufLen = (this->tileLength > maxTailLen) ? this->tileLength : maxTailLen;

        pipe.InitBuffer(inQueueX, BUFFER_NUM, bufLen * sizeof(half));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, bufLen * sizeof(half));
        pipe.InitBuffer(tmpBuf0, bufLen * sizeof(float));
        pipe.InitBuffer(tmpBuf1, bufLen * sizeof(float));
        pipe.InitBuffer(tmpBuf2, bufLen * sizeof(float));
        pipe.InitBuffer(tmpBuf3, bufLen * sizeof(float));
        pipe.InitBuffer(tmpBuf4, bufLen * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        if (this->tailLength != 0) {
            CopyInTail();
        }
        for (uint32_t i = 0; i < this->loopCount; i++) {
            CopyIn((int32_t)i);
            Compute((int32_t)i);
            CopyOut((int32_t)i);
        }
        if (this->tailLength != 0) {
            ComputeTail();
            CopyOutTail();
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        AscendC::LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        AscendC::DataCopy(xLocal, xGm[progress * this->tileLength], this->tileLength);
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        AscendC::LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        AscendC::LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();
        AtanhCompute(xLocal, yLocal, this->tileLength);
        outQueueY.EnQue(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        AscendC::LocalTensor<half> yLocal = outQueueY.DeQue<half>();
        AscendC::DataCopy(yGm[progress * this->tileLength], yLocal, this->tileLength);
        outQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyInTail()
    {
        AscendC::LocalTensor<half> xTail = inQueueX.AllocTensor<half>();
        AscendC::DataCopyPad(xTail, xGm[this->loopCount * this->tileLength], this->tailLength);
        inQueueX.EnQue(xTail);
    }

    __aicore__ inline void ComputeTail()
    {
        AscendC::LocalTensor<half> xTail = inQueueX.DeQue<half>();
        AscendC::LocalTensor<half> yTail = outQueueY.AllocTensor<half>();
        AtanhCompute(xTail, yTail, this->tailLength);
        outQueueY.EnQue(yTail);
        inQueueX.FreeTensor(xTail);
    }

    __aicore__ inline void CopyOutTail()
    {
        AscendC::LocalTensor<half> yTail = outQueueY.DeQue<half>();
        AscendC::DataCopyPad(yGm[this->loopCount * this->tileLength], yTail, this->tailLength);
        outQueueY.FreeTensor(yTail);
    }

    // atanh(x) = 0.5 * ln((1+x)/(1-x)) = 0.5 * (ln(1+x) - ln(1-x))
    __aicore__ inline void AtanhCompute(AscendC::LocalTensor<half> &xLocal,
                                        AscendC::LocalTensor<half> &yLocal,
                                        uint32_t count)
    {
        AscendC::LocalTensor<float> xF32 = tmpBuf0.Get<float>();
        AscendC::LocalTensor<float> onePlusX = tmpBuf1.Get<float>();
        AscendC::LocalTensor<float> oneMinusX = tmpBuf2.Get<float>();
        AscendC::LocalTensor<float> lnPlus = tmpBuf3.Get<float>();
        AscendC::LocalTensor<float> lnMinus = tmpBuf4.Get<float>();

        AscendC::Cast(xF32, xLocal, AscendC::RoundMode::CAST_NONE, count);    // x -> fp32
        AscendC::Adds(onePlusX, xF32, 1.0f, count);                           // 1 + x
        AscendC::Adds(oneMinusX, xF32, -1.0f, count);                         // x - 1
        AscendC::Muls(oneMinusX, oneMinusX, -1.0f, count);                    // 1 - x
        AscendC::Ln(lnPlus, onePlusX, count);                                 // ln(1 + x)
        AscendC::Ln(lnMinus, oneMinusX, count);                               // ln(1 - x)
        AscendC::Sub(onePlusX, lnPlus, lnMinus, count);                       // ln(1+x) - ln(1-x)
        AscendC::Muls(onePlusX, onePlusX, 0.5f, count);                       // 0.5 * (ln(1+x) - ln(1-x))
        AscendC::Cast(yLocal, onePlusX, AscendC::RoundMode::CAST_RINT, count); // 收窄到 fp16
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueX;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmpBuf0;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmpBuf1;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmpBuf2;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmpBuf3;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmpBuf4;
    AscendC::GlobalTensor<half> xGm;
    AscendC::GlobalTensor<half> yGm;
    uint32_t blockOffset;
    uint32_t blockLength;
    uint32_t tileNum;
    uint32_t tileLength;
    uint32_t loopCount;
    uint32_t tailLength;
};

extern "C" __global__ __aicore__ void atanh_custom(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(AtanhCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);

    KernelAtanh op;
    op.Init(x, y, tilingData.totalLength, tilingData.tileNum);
    op.Process();
}

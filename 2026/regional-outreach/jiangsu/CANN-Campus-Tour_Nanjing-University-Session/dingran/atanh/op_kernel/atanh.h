/*!
 * \file atanh.h
 * \brief atanh 算子 kernel 类定义
 *
 * 反双曲正切：y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))
 * - 输入输出均为 float16 / ND / 四维 [N4, N3, N2, N1]
 * - 多核切分：每核负责一段连续区间，总长不整除时末核处理剩余部分
 * - 核内分块：完整 tile 走 DataCopy（32B 对齐），尾块走 DataCopyPad
 *   （硬件自动补 dummy 至 32B 对齐，搬出 GM 时丢弃），任意形状不丢元素
 * - 矢量计算采用 float32 中间精度（atanh 需要 ln/div，half 精度不足，
 *   尤其 |x| 接近 1 时），首尾各一次类型转换
 * - 双缓冲（BUFFER_NUM=2）：拷贝单元与向量单元流水并行
 */

#ifndef ATANH_H
#define ATANH_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "atanh_tiling_data.h"
#include "atanh_tiling_key.h"

namespace NsAtanh {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2; // 每队列 buffer 块数（双缓冲）

template <typename DT_X>
class Atanh {
public:
    __aicore__ inline Atanh() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const AtanhTilingData* tilingData)
    {
        this->totalLength = tilingData->totalLength;
        this->blockLength = tilingData->blockLength;
        this->tileLength = tilingData->tileLength;

        // 多核切分：核 blockIdx 负责 [blockStart, blockStart + blockLen)；
        // totalLength 不能被 blockLength 整除时，末核按 totalLength 截断，
        // 保证无遗漏、无重叠
        this->blockStart = GetBlockIdx() * this->blockLength;
        this->blockLen = 0;
        if (this->blockStart < this->totalLength) {
            this->blockLen = (this->blockStart + this->blockLength <= this->totalLength)
                                 ? this->blockLength
                                 : (this->totalLength - this->blockStart);
        }

        // 设置本核的 Global Memory 视图（全局偏移 + 本核长度）
        inputGM.SetGlobalBuffer((__gm__ DT_X*)x + this->blockStart, this->blockLen);
        outputGM.SetGlobalBuffer((__gm__ DT_X*)y + this->blockStart, this->blockLen);

        // 为队列分配 UB 内存（按最大 tile 长度分配，尾块只用到其中一部分）
        pipe.InitBuffer(inputQueue, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(outputQueue, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        // float32 中间 buffer（atanh 需 ln/div，half 精度不足）
        pipe.InitBuffer(tmpQueue1, BUFFER_NUM, this->tileLength * sizeof(float));
        pipe.InitBuffer(tmpQueue2, BUFFER_NUM, this->tileLength * sizeof(float));
        pipe.InitBuffer(tmpQueue3, BUFFER_NUM, this->tileLength * sizeof(float));

        // 单核内分块数（向上取整）；blockLen = 0 时 tileNum = 0，直接空转
        this->tileNum = (this->blockLen + this->tileLength - 1) / this->tileLength;
    }

    __aicore__ inline void Process()
    {
        for (uint32_t i = 0; i < this->tileNum; i++) {
            // 尾块边界：最后一个 tile 的有效长度 = blockLen - i * tileLength（<= tileLength）
            uint32_t curLen = (i == this->tileNum - 1) ? (this->blockLen - i * this->tileLength)
                                                       : this->tileLength;
            CopyIn(i, curLen);
            Compute(curLen);
            CopyOut(i, curLen);
        }
    }

private:
    // 构造单块 DataCopyPad 搬运参数（blockLen 单位：字节）
    __aicore__ inline void MakeCopyParams(DataCopyExtParams& params, uint32_t curLen)
    {
        params.blockCount = 1;
        params.blockLen = static_cast<uint32_t>(curLen * sizeof(DT_X));
        params.srcStride = 0;
        params.dstStride = 0;
        params.rsv = 0;
    }

    __aicore__ inline void CopyIn(uint32_t progress, uint32_t curLen)
    {
        // GMEM -> UB：搬入本核第 progress 块的 curLen 个元素
        LocalTensor<DT_X> xLocal = inputQueue.AllocTensor<DT_X>();
        if (curLen * sizeof(DT_X) % 32 == 0) {
            // 32B 对齐块（完整 tile）：普通 DataCopy
            DataCopy(xLocal, inputGM[progress * this->tileLength], curLen);
        } else {
            // 尾块（非 32B 对齐）：DataCopyPad，硬件自动补 dummy 至 32B 对齐
            DataCopyExtParams params;
            MakeCopyParams(params, curLen);
            DataCopyPadExtParams<DT_X> padParams;
            padParams.isPad = false;
            padParams.leftPadding = 0;
            padParams.rightPadding = 0;
            padParams.paddingValue = static_cast<DT_X>(0.0f); // isPad=false 时不使用
            DataCopyPad(xLocal, inputGM[progress * this->tileLength], params, padParams);
        }
        inputQueue.EnQue(xLocal);
    }

    __aicore__ inline void Compute(uint32_t curLen)
    {
        // 矢量计算：y = 0.5 * ln((1 + x) / (1 - x))，float32 中间精度
        LocalTensor<DT_X> xLocal = inputQueue.DeQue<DT_X>();
        LocalTensor<DT_X> yLocal = outputQueue.AllocTensor<DT_X>();
        LocalTensor<float> tmp1 = tmpQueue1.AllocTensor<float>();
        LocalTensor<float> tmp2 = tmpQueue2.AllocTensor<float>();
        LocalTensor<float> tmp3 = tmpQueue3.AllocTensor<float>();

        // 1. half -> float32（低精度转高精度，无损失）
        Cast(tmp1, xLocal, RoundMode::CAST_NONE, curLen);
        // 2. tmp2 = 1 + x
        Adds(tmp2, tmp1, 1.0f, curLen);
        // 3. tmp3 = 1 - x（先取负再加 1）
        Muls(tmp3, tmp1, -1.0f, curLen);
        Adds(tmp3, tmp3, 1.0f, curLen);
        // 4. tmp2 = (1 + x) / (1 - x)
        Div(tmp2, tmp2, tmp3, curLen);
        // 5. tmp2 = ln((1 + x) / (1 - x))
        Ln(tmp2, tmp2, curLen);
        // 6. tmp2 = 0.5 * ln((1 + x) / (1 - x))
        Muls(tmp2, tmp2, 0.5f, curLen);
        // 7. float32 -> half（高精度转低精度，四舍五入）
        Cast(yLocal, tmp2, RoundMode::CAST_ROUND, curLen);

        outputQueue.EnQue<DT_X>(yLocal);
        inputQueue.FreeTensor(xLocal);
        tmpQueue1.FreeTensor(tmp1);
        tmpQueue2.FreeTensor(tmp2);
        tmpQueue3.FreeTensor(tmp3);
    }

    __aicore__ inline void CopyOut(uint32_t progress, uint32_t curLen)
    {
        // UB -> GMEM：搬出本核第 progress 块的 curLen 个结果
        LocalTensor<DT_X> yLocal = outputQueue.DeQue<DT_X>();
        if (curLen * sizeof(DT_X) % 32 == 0) {
            // 32B 对齐块（完整 tile）：普通 DataCopy
            DataCopy(outputGM[progress * this->tileLength], yLocal, curLen);
        } else {
            // 尾块（非 32B 对齐）：DataCopyPad（UB 侧自动补 dummy，写入 GM 时丢弃）
            DataCopyExtParams params;
            MakeCopyParams(params, curLen);
            DataCopyPad(outputGM[progress * this->tileLength], yLocal, params);
        }
        outputQueue.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue;
    TQue<QuePosition::VECCALC, BUFFER_NUM> tmpQueue1;
    TQue<QuePosition::VECCALC, BUFFER_NUM> tmpQueue2;
    TQue<QuePosition::VECCALC, BUFFER_NUM> tmpQueue3;

    GlobalTensor<DT_X> inputGM;
    GlobalTensor<DT_X> outputGM;

    uint32_t totalLength;   // 总元素数
    uint32_t blockLength;   // 每核基准长度
    uint32_t tileLength;    // 单 tile 元素数
    uint32_t blockStart;    // 本核起始元素下标
    uint32_t blockLen;      // 本核元素数
    uint32_t tileNum;       // 本核内分块数
};

} // namespace NsAtanh

#endif // ATANH_H

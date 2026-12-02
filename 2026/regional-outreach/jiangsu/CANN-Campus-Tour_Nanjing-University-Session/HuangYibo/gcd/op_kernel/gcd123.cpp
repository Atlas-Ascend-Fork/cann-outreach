// Kernel侧核函数实现：GCD（最大公约数），支持 4 维 Broadcast
//
// 计算语义：float16 输入逐元素四舍五入为最接近的整数（远离零方向舍入），
// 按欧几里得算法求最大公约数（负数先取绝对值，gcd(0, 0) = 0），
// 结果写回 float16（float16 可表示值求得的 GCD 仍可被 float16 精确表示）。
#include "kernel_operator.h"

#include "gcd123_tiling.h"
#include "tiling_key_gcd123.h"

constexpr int32_t BUFFER_NUM = 1;   // 单缓冲（标量逐元素计算场景无需双缓冲）
constexpr uint32_t SEG_LEN = 1024;  // 单次处理的最大元素个数（UB 预算控制）

template <class DT_X>
class KernelGcd123 {
public:
    __aicore__ inline KernelGcd123() {}

    __aicore__ inline void Init(GM_ADDR self, GM_ADDR other, GM_ADDR out, const Gcd123TilingData &tiling) {
        // 每核连续处理区间：[coreStart_, coreStart_ + coreLen_)，余数分给前 tail 个核
        uint32_t total = tiling.totalLength;
        uint32_t blockNum = static_cast<uint32_t>(AscendC::GetBlockNum());
        uint32_t base = total / blockNum;
        uint32_t tail = total % blockNum;
        uint32_t blockIdx = static_cast<uint32_t>(AscendC::GetBlockIdx());
        coreStart_ = blockIdx * base + ((blockIdx < tail) ? blockIdx : tail);
        coreLen_ = base + ((blockIdx < tail) ? 1 : 0);

        // 拷贝 shape，并预计算 Broadcast 步长（size-1 的维度步长为 0）
        for (uint32_t i = 0; i < 4; ++i) {
            outShape_[i] = tiling.outShape[i];
            selfShape_[i] = tiling.selfShape[i];
            otherShape_[i] = tiling.otherShape[i];
        }
        selfStride_[0] = (selfShape_[0] == 1) ? 0 : selfShape_[1] * selfShape_[2] * selfShape_[3];
        selfStride_[1] = (selfShape_[1] == 1) ? 0 : selfShape_[2] * selfShape_[3];
        selfStride_[2] = (selfShape_[2] == 1) ? 0 : selfShape_[3];
        otherStride_[0] = (otherShape_[0] == 1) ? 0 : otherShape_[1] * otherShape_[2] * otherShape_[3];
        otherStride_[1] = (otherShape_[1] == 1) ? 0 : otherShape_[2] * otherShape_[3];
        otherStride_[2] = (otherShape_[2] == 1) ? 0 : otherShape_[3];

        selfGm.SetGlobalBuffer((__gm__ DT_X *)self, total);
        otherGm.SetGlobalBuffer((__gm__ DT_X *)other, total);
        outGm.SetGlobalBuffer((__gm__ DT_X *)out, total);

        pipe.InitBuffer(inQueueSelf, BUFFER_NUM, SEG_LEN * sizeof(DT_X));
        pipe.InitBuffer(inQueueOther, BUFFER_NUM, SEG_LEN * sizeof(DT_X));
        pipe.InitBuffer(outQueue, BUFFER_NUM, SEG_LEN * sizeof(DT_X));
        pipe.InitBuffer(tmpSelfF, SEG_LEN * sizeof(float));
        pipe.InitBuffer(tmpOtherF, SEG_LEN * sizeof(float));
        pipe.InitBuffer(tmpOutF, SEG_LEN * sizeof(float));
    }

    __aicore__ inline void Process() {
        uint32_t idx = coreStart_;
        uint32_t end = coreStart_ + coreLen_;
        uint32_t n1 = outShape_[3];
        uint32_t n2n1 = outShape_[2] * n1;
        uint32_t n3n2n1 = outShape_[1] * n2n1;
        while (idx < end) {
            // 线性索引分解为 4 维坐标 (n4, n3, n2, n1off)
            uint32_t n4 = idx / n3n2n1;
            uint32_t rem = idx - n4 * n3n2n1;
            uint32_t n3 = rem / n2n1;
            uint32_t n2 = (rem - n3 * n2n1) / n1;
            uint32_t n1off = rem - n3 * n2n1 - n2 * n1;

            // 本段长度：不超过本行剩余、本核剩余，且不超过 UB 预算
            uint32_t segLen = n1 - n1off;
            uint32_t remain = end - idx;
            if (segLen > remain) {
                segLen = remain;
            }
            if (segLen > SEG_LEN) {
                segLen = SEG_LEN;
            }

            // 两个输入在该输出行对应的基地址（Broadcast 展开）
            uint32_t selfRowBase = n4 * selfStride_[0] + n3 * selfStride_[1] + n2 * selfStride_[2];
            uint32_t otherRowBase = n4 * otherStride_[0] + n3 * otherStride_[1] + n2 * otherStride_[2];

            CopyIn(segLen, n1off, selfRowBase, otherRowBase);
            Compute(segLen);
            CopyOut(idx, segLen);
            idx += segLen;
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t segLen, uint32_t n1off, uint32_t selfRowBase, uint32_t otherRowBase) {
        uint32_t copyLen = static_cast<uint32_t>(segLen * sizeof(DT_X));
        // blockCount=1, blockLen=copyLen 字节, 无块间步长（GM 侧字节 / UB 侧 32B 块）
        AscendC::DataCopyExtParams copyParams{1, copyLen, 0, 0, 0};
        // isPad=false：不对齐部分由硬件自动填充
        AscendC::DataCopyPadExtParams<DT_X> padParams{false, 0, 0, DT_X()};

        AscendC::LocalTensor<DT_X> selfLocal = inQueueSelf.AllocTensor<DT_X>();
        if (selfShape_[3] == 1) {
            // 第4维为 1：单元素广播填充到 segLen 个元素
            AscendC::Duplicate(selfLocal, selfGm.GetValue(selfRowBase), segLen);
        } else {
            AscendC::DataCopyPad(selfLocal, selfGm[selfRowBase + n1off], copyParams, padParams);
        }
        inQueueSelf.EnQue(selfLocal);

        AscendC::LocalTensor<DT_X> otherLocal = inQueueOther.AllocTensor<DT_X>();
        if (otherShape_[3] == 1) {
            AscendC::Duplicate(otherLocal, otherGm.GetValue(otherRowBase), segLen);
        } else {
            AscendC::DataCopyPad(otherLocal, otherGm[otherRowBase + n1off], copyParams, padParams);
        }
        inQueueOther.EnQue(otherLocal);
    }

    __aicore__ inline void Compute(uint32_t segLen) {
        AscendC::LocalTensor<DT_X> selfLocal = inQueueSelf.DeQue<DT_X>();
        AscendC::LocalTensor<DT_X> otherLocal = inQueueOther.DeQue<DT_X>();
        AscendC::LocalTensor<DT_X> outLocal = outQueue.AllocTensor<DT_X>();

        AscendC::LocalTensor<float> selfF = tmpSelfF.Get<float>();
        AscendC::LocalTensor<float> otherF = tmpOtherF.Get<float>();
        AscendC::LocalTensor<float> outF = tmpOutF.Get<float>();

        // float16 -> float32
        AscendC::Cast(selfF, selfLocal, AscendC::RoundMode::CAST_NONE, segLen);
        AscendC::Cast(otherF, otherLocal, AscendC::RoundMode::CAST_NONE, segLen);

        // Scalar 逐元素求 GCD（欧几里得算法）
        for (uint32_t i = 0; i < segLen; ++i) {
            int32_t a = RoundToInt32(selfF.GetValue(i));
            int32_t b = RoundToInt32(otherF.GetValue(i));
            if (a < 0) {
                a = -a;
            }
            if (b < 0) {
                b = -b;
            }
            while (b != 0) {
                int32_t t = a % b;
                a = b;
                b = t;
            }
            outF.SetValue(i, static_cast<float>(a));
        }

        // float32 -> float16
        AscendC::Cast(outLocal, outF, AscendC::RoundMode::CAST_RINT, segLen);

        outQueue.EnQue<DT_X>(outLocal);
        inQueueSelf.FreeTensor(selfLocal);
        inQueueOther.FreeTensor(otherLocal);
    }

    __aicore__ inline void CopyOut(uint32_t idx, uint32_t segLen) {
        AscendC::LocalTensor<DT_X> outLocal = outQueue.DeQue<DT_X>();
        AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(segLen * sizeof(DT_X)), 0, 0, 0};
        AscendC::DataCopyPad(outGm[idx], outLocal, copyParams);
        outQueue.FreeTensor(outLocal);
    }

    // 四舍五入到最接近的整数（远离零方向舍入）
    __aicore__ inline int32_t RoundToInt32(float v) const {
        float r = (v >= 0.0f) ? (v + 0.5f) : (v - 0.5f);
        return static_cast<int32_t>(r);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueSelf;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueOther;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueue;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmpSelfF;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmpOtherF;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmpOutF;
    AscendC::GlobalTensor<DT_X> selfGm;
    AscendC::GlobalTensor<DT_X> otherGm;
    AscendC::GlobalTensor<DT_X> outGm;
    uint32_t coreStart_;
    uint32_t coreLen_;
    uint32_t outShape_[4];
    uint32_t selfShape_[4];
    uint32_t otherShape_[4];
    uint32_t selfStride_[3];
    uint32_t otherStride_[3];
};

template <typename DT_X>
__global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(Gcd123TilingData);
    GET_TILING_DATA_WITH_STRUCT(Gcd123TilingData, tiling_data, tiling);
    KernelGcd123<DT_X> op;
    op.Init(self, other, out, tiling_data);
    op.Process();
}

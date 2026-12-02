/*!
 * \file addcmul.h
 * \brief Addcmul optimized Ascend C kernel.
 *
 * The workload in this exercise is small (8 * 2048 elements).  A queue-based
 * double-buffer pipeline often costs more than it hides for this workload.
 * This implementation uses single UB buffers and performs one direct
 * GM->UB / vector / UB->GM pass per tile.  FP16 still uses FP32 intermediates
 * to preserve the numerical behavior of the validated implementation.
 */
#ifndef ADDCMUL_H
#define ADDCMUL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"

namespace NsAddcmul {
using namespace AscendC;

template <typename T>
class Addcmul {
public:
    __aicore__ inline Addcmul() {}
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                const AddcmulTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessTile(int64_t offset, int32_t count);

    TPipe pipe;
    // Single-buffer UB storage: no EnQue/DeQue or queue bookkeeping.
    TBuf<QuePosition::VECCALC> inputBuf;
    TBuf<QuePosition::VECCALC> x1Buf;
    TBuf<QuePosition::VECCALC> x2Buf;
    TBuf<QuePosition::VECCALC> outputBuf;
    TBuf<QuePosition::VECCALC> tmpBuf0;
    TBuf<QuePosition::VECCALC> tmpBuf1;
    TBuf<QuePosition::VECCALC> tmpBuf2;
    TBuf<QuePosition::VECCALC> tmpBuf3;

    GlobalTensor<T> inputGM;
    GlobalTensor<T> x1GM;
    GlobalTensor<T> x2GM;
    GlobalTensor<T> outputGM;

    int64_t totalLength_ = 0;
    int64_t blockLength_ = 0;
    int64_t tileLength_ = 0;
    float value_ = 1.0f;
    int32_t eventMte2ToVec_ = 0;
    int32_t eventVecToMte3_ = 0;
};

template <typename T>
__aicore__ inline void Addcmul<T>::Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                        const AddcmulTilingData* tilingData)
{
    totalLength_ = tilingData->totalNum;
    blockLength_ = tilingData->blockFactor;
    tileLength_ = tilingData->ubFactor;
    value_ = tilingData->value;

    inputGM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input), totalLength_);
    x1GM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1), totalLength_);
    x2GM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2), totalLength_);
    outputGM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), totalLength_);

    const uint32_t elemBytes = static_cast<uint32_t>(sizeof(T));
    const uint32_t tileBytes = static_cast<uint32_t>(tileLength_) * elemBytes;
    pipe.InitBuffer(inputBuf, tileBytes);
    pipe.InitBuffer(x1Buf, tileBytes);
    pipe.InitBuffer(x2Buf, tileBytes);
    pipe.InitBuffer(outputBuf, tileBytes);

    // Temporary buffers are only needed for arithmetic intermediates.
    const uint32_t fp32Bytes = static_cast<uint32_t>(tileLength_) * sizeof(float);
    if constexpr (sizeof(T) == sizeof(half)) {
        pipe.InitBuffer(tmpBuf0, fp32Bytes);
        pipe.InitBuffer(tmpBuf1, fp32Bytes);
        pipe.InitBuffer(tmpBuf2, fp32Bytes);
        pipe.InitBuffer(tmpBuf3, fp32Bytes);
    } else {
        pipe.InitBuffer(tmpBuf0, fp32Bytes);
    }

    // TBuf-based kernels must explicitly order the MTE2, Vector and MTE3
    // pipelines. Fetch event IDs from TPipe instead of hard-coding them.
    eventMte2ToVec_ = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    eventVecToMte3_ = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
}

template <typename T>
__aicore__ inline void Addcmul<T>::ProcessTile(int64_t offset, int32_t count)
{
    LocalTensor<T> inputLocal = inputBuf.Get<T>();
    LocalTensor<T> x1Local = x1Buf.Get<T>();
    LocalTensor<T> x2Local = x2Buf.Get<T>();
    LocalTensor<T> outputLocal = outputBuf.Get<T>();

    // Three independent contiguous loads.  Tiling guarantees aligned starts
    // and aligned full tiles; the final tile is handled with its exact count.
    DataCopy(inputLocal, inputGM[offset], static_cast<uint32_t>(count));
    DataCopy(x1Local, x1GM[offset], static_cast<uint32_t>(count));
    DataCopy(x2Local, x2GM[offset], static_cast<uint32_t>(count));

    SetFlag<HardEvent::MTE2_V>(eventMte2ToVec_);
    WaitFlag<HardEvent::MTE2_V>(eventMte2ToVec_);

    if constexpr (sizeof(T) == sizeof(half)) {
        LocalTensor<float> inputFp32 = tmpBuf0.Get<float>();
        LocalTensor<float> x1Fp32 = tmpBuf1.Get<float>();
        LocalTensor<float> x2Fp32 = tmpBuf2.Get<float>();
        LocalTensor<float> productFp32 = tmpBuf3.Get<float>();

        Cast(inputFp32, inputLocal, RoundMode::CAST_NONE, count);
        Cast(x1Fp32, x1Local, RoundMode::CAST_NONE, count);
        Cast(x2Fp32, x2Local, RoundMode::CAST_NONE, count);
        Mul(productFp32, x1Fp32, x2Fp32, count);
        Muls(x1Fp32, productFp32, value_, count);
        Add(x2Fp32, inputFp32, x1Fp32, count);
        Cast(outputLocal, x2Fp32, RoundMode::CAST_RINT, count);
    } else {
        LocalTensor<float> scaledProduct = tmpBuf0.Get<float>();
        Mul(outputLocal, x1Local, x2Local, count);
        Muls(scaledProduct, outputLocal, value_, count);
        Add(outputLocal, inputLocal, scaledProduct, count);
    }

    SetFlag<HardEvent::V_MTE3>(eventVecToMte3_);
    WaitFlag<HardEvent::V_MTE3>(eventVecToMte3_);
    DataCopy(outputGM[offset], outputLocal, static_cast<uint32_t>(count));
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
{
    if (totalLength_ <= 0 || blockLength_ <= 0 || tileLength_ <= 0) {
        return;
    }

    const int64_t blockOffset = static_cast<int64_t>(GetBlockIdx()) * blockLength_;
    if (blockOffset >= totalLength_) {
        return;
    }

    int64_t blockCount = totalLength_ - blockOffset;
    if (blockCount > blockLength_) {
        blockCount = blockLength_;
    }

    const int64_t loopCount = (blockCount + tileLength_ - 1) / tileLength_;
    for (int64_t i = 0; i < loopCount; ++i) {
        const int64_t localOffset = i * tileLength_;
        int64_t count = blockCount - localOffset;
        if (count > tileLength_) {
            count = tileLength_;
        }
        ProcessTile(blockOffset + localOffset, static_cast<int32_t>(count));
    }
}

} // namespace NsAddcmul
#endif // ADDCMUL_H

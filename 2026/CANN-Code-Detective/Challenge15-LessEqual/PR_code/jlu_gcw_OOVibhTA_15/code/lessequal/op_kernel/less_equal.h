#ifndef LESSEQUAL_H
#define LESSEQUAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"

namespace NsLessEqual {
using namespace AscendC;

template <typename T>
class LessEqual {
public:
    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tiling)
    {
        const int64_t start = GetBlockIdx() * tiling->blockFactor;
        const int64_t left = tiling->totalNum - start;
        length = left < tiling->blockFactor ? left : tiling->blockFactor;
        if (length <= 0) {
            return;
        }
        // Bound scratch usage even when invoked from a single-block kernel test.
        tile = tiling->ubFactor < 1024 ? tiling->ubFactor : 1024;
        lhs.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + start, length);
        rhs.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + start, length);
        result.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y) + start, length);
        pipe.InitBuffer(inputs, 1, 2 * tile * sizeof(T));
        pipe.InitBuffer(outputs, 1, tile);
        pipe.InitBuffer(maskBuf, tile / 8);
        pipe.InitBuffer(trueBuf, tile * sizeof(half));
        pipe.InitBuffer(falseBuf, tile * sizeof(half));
        pipe.InitBuffer(selectedBuf, tile * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        if (length <= 0) {
            return;
        }
        LocalTensor<half> ones = trueBuf.Get<half>();
        LocalTensor<half> zeros = falseBuf.Get<half>();
        Duplicate(ones, static_cast<half>(1), tile);
        Duplicate(zeros, static_cast<half>(0), tile);
        for (int64_t offset = 0; offset < length; offset += tile) {
            const uint32_t count = length - offset < tile ? length - offset : tile;
            CopyIn(offset, count);
            Compute(count, ones, zeros);
            CopyOut(offset, count);
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t offset, uint32_t count)
    {
        LocalTensor<T> pair = inputs.AllocTensor<T>();
        DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(pair, lhs[offset], copy, pad);
        DataCopyPad(pair[tile], rhs[offset], copy, pad);
        inputs.EnQue(pair);
    }

    __aicore__ inline void Compute(uint32_t count, LocalTensor<half> ones, LocalTensor<half> zeros)
    {
        LocalTensor<T> pair = inputs.DeQue<T>();
        LocalTensor<uint8_t> mask = maskBuf.Get<uint8_t>();
        LocalTensor<half> selected = selectedBuf.Get<half>();
        LocalTensor<uint8_t> bytes = outputs.AllocTensor<uint8_t>();
        Compare(mask, pair, pair[tile], CMPMODE::LE, count);
        PipeBarrier<PIPE_V>();
        Select(selected, mask, ones, zeros, SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
        PipeBarrier<PIPE_V>();
        Cast(bytes, selected, RoundMode::CAST_NONE, count);
        outputs.EnQue(bytes);
        inputs.FreeTensor(pair);
    }

    __aicore__ inline void CopyOut(int64_t offset, uint32_t count)
    {
        LocalTensor<uint8_t> bytes = outputs.DeQue<uint8_t>();
        DataCopyExtParams copy{1, count, 0, 0, 0};
        DataCopyPad(result[offset], bytes, copy);
        outputs.FreeTensor(bytes);
    }

    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputs;
    TQue<QuePosition::VECOUT, 1> outputs;
    TBuf<QuePosition::VECCALC> maskBuf, trueBuf, falseBuf, selectedBuf;
    GlobalTensor<T> lhs, rhs;
    GlobalTensor<uint8_t> result;
    int64_t length = 0;
    uint32_t tile = 0;
};
} // namespace NsLessEqual
#endif

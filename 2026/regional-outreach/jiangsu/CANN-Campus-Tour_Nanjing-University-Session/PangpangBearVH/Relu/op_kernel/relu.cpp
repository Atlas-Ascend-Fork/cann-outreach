#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void relu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace,
                                           GM_ADDR tiling) {
    GET_TILING_DATA(data, tiling);
    if (data.elements == 0) return;
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputs;
    TQue<QuePosition::VECOUT, 1> outputs;
    const uint32_t tile = data.tileElements;
    pipe.InitBuffer(inputs, 1, tile * sizeof(half));
    pipe.InitBuffer(outputs, 1, tile * sizeof(half));
    GlobalTensor<half> src, dst;
    src.SetGlobalBuffer((__gm__ half *)x, data.elements);
    dst.SetGlobalBuffer((__gm__ half *)y, data.elements);
    // Distribute whole tiles across cores; only the final tile can be short.
    const uint64_t stride = static_cast<uint64_t>(GetBlockNum()) * tile;
    for (uint64_t offset = static_cast<uint64_t>(GetBlockIdx()) * tile;
         offset < data.elements; offset += stride) {
        const uint64_t left = data.elements - offset;
        const uint32_t n = left < tile ? static_cast<uint32_t>(left) : tile;
        DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(half)), 0, 0, 0};
        DataCopyPadExtParams<half> pad{false, 0, 0, 0};
        auto input = inputs.AllocTensor<half>();
        DataCopyPad(input, src[offset], copy, pad);
        inputs.EnQue(input);
        input = inputs.DeQue<half>();
        auto output = outputs.AllocTensor<half>();
        AscendC::Relu(output, input, n);
        outputs.EnQue(output);
        inputs.FreeTensor(input);
        output = outputs.DeQue<half>();
        DataCopyPad(dst[offset], output, copy);
        outputs.FreeTensor(output);
    }
}

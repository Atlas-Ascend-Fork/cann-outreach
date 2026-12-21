#include "kernel_operator.h"
#include "relu_kernel.h"

using namespace AscendC;

namespace Relu {

template <typename T>
class ReluKernel {
public:
    RELU_KERNEL_CLASS(ReluKernel);

    __init_kernel__(ReluKernel)
    {
        // Initialize pipeline buffers for input and output.
        // Relu processes elements independently, so we use a simple
        // single-buffer pipeline with double buffering for throughput.
        pipeConfig = TPIPE_CONFIG_INIT(
            BUFFER_NUM,  // number of buffers
            TILE_NUM     // tile size per buffer
        );

        // Allocate input buffer.
        AllocateInputBuf(inputBuf, pipeConfig);

        // Allocate output buffer.
        AllocateOutputBuf(outputBuf, pipeConfig);
    }

    __process__(ReluKernel)
    {
        // Get tiling parameters.
        uint64_t totalElements = GetTilingData()->totalElements;
        uint32_t blockDim = GetTilingData()->blockDim;
        uint32_t perBlockIter = GetTilingData()->perBlockIter;

        // Compute the range of elements this block processes.
        uint32_t blockIdx = GetBlockIdx();
        uint64_t startIdx = static_cast<uint64_t>(blockIdx) * perBlockIter;
        uint64_t endIdx = startIdx + perBlockIter;
        if (endIdx > totalElements) {
            endIdx = totalElements;
        }

        // Process elements in chunks.
        uint64_t offset = startIdx;
        while (offset < endIdx) {
            uint64_t chunkSize = endIdx - offset;
            if (chunkSize > TILE_NUM) {
                chunkSize = TILE_NUM;
            }

            // Load input chunk from GM to shared buffer.
            LoadData<TILE_NUM>(
                inputBuf,
                inputGlobal,
                offset,
                chunkSize
            );

            // Wait for load to complete.
            SetFlag<PIPE_MTE2>(inputBuf);
            WaitFlag<PIPE_MTE2>(inputBuf);

            // Apply Relu: out = max(in, 0).
            // For float16, compare each element with zero.
            ReluCompute<TILE_NUM>(inputBuf, outputBuf, chunkSize);

            // Signal compute done.
            SetFlag<PIPE_V>(outputBuf);
            WaitFlag<PIPE_V>(outputBuf);

            // Store output chunk from shared buffer to GM.
            StoreData<TILE_NUM>(
                outputBuf,
                outputGlobal,
                offset,
                chunkSize
            );

            // Wait for store to complete.
            SetFlag<PIPE_MTE3>(outputBuf);
            WaitFlag<PIPE_MTE3>(outputBuf);

            offset += chunkSize;
        }

        // Wait for all pipelines to drain.
        PipeBarrier<PIPE_ALL>();
    }

private:
    // Apply Relu activation to a chunk of data.
    // Relu(x) = max(x, 0)
    template <uint32_t tileSize>
    void ReluCompute(const TBuf<TILE_NUM> &inputBuf, TBuf<TILE_NUM> &outputBuf, uint32_t size) {
        // Use the Ascend C vector API to compute max(input, 0).
        // Duplicate zero into a local buffer for comparison.
        LocalTensor<T> zeroTensor = AllocateLocalTensor<T>(tileSize);
        Duplicate<T>(zeroTensor, static_cast<T>(0), size);

        // Compute max(input, 0) element-wise.
        Max(inputBuf, outputBuf, zeroTensor, size);
    }

    // Load data from GM to shared buffer.
    template <uint32_t tileSize>
    void LoadData(
        const TBuf<TILE_NUM> &buf,
        const TGlobal &global,
        uint64_t offset,
        uint32_t size) {
        // Use DataCopy for bulk transfer from GM.
        DataCopy<TILE_NUM>(buf, global[offset], size);
    }

    // Store data from shared buffer to GM.
    template <uint32_t tileSize>
    void StoreData(
        const TBuf<TILE_NUM> &buf,
        const TGlobal &global,
        uint64_t offset,
        uint32_t size) {
        DataCopy<TILE_NUM>(global[offset], buf, size);
    }

    TGlobal inputGlobal;
    TGlobal outputGlobal;
    TBuf<TILE_NUM> inputBuf;
    TBuf<TILE_NUM> outputBuf;
    TPIPE_CONFIG pipeConfig;
};

}  // namespace Relu

// Kernel entry point.
extern "C" {
__global__ void relu_kernel_entry() {
    Relu::ReluKernel<half> kernel;
    kernel.__init_kernel__();
    kernel.__process__();
}
}
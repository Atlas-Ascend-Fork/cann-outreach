#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;    // 双缓冲: 搬第 i 块时, 算第 i-1 块
constexpr int32_t TILE_LEN   = 1024; // 每次搬 1024 个 half (4KB)

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}

    // 由 tiling 决定: 总共多少元素, 分成 blockNum 个核
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength)
    {
        // 910B 一个 AI Core 里有 2 个 AIV (向量核), 1:2
        // 所以真正参与计算的是 coreNum = blockDim * 2, 编号 0 .. coreNum-1
#if defined(__DAV_C220__)
        constexpr uint32_t AIV_PER_CORE = 2;
#else
        constexpr uint32_t AIV_PER_CORE = 1;
#endif
        uint32_t coreNum = GetBlockNum() * AIV_PER_CORE;
        uint32_t coreIdx = GetBlockIdx();

        uint32_t perCore = totalLength / coreNum;
        uint32_t offset  = perCore * coreIdx;

        blockLength = (offset < totalLength) ? perCore : 0;
        if (coreIdx == coreNum - 1) {
            blockLength = totalLength - offset;   // 最后一个核吃掉除不尽的余数
        }

        // 每个核只看自己那一段显存
        x1Gm.SetGlobalBuffer((__gm__ half *)x + offset, blockLength);
        x2Gm.SetGlobalBuffer((__gm__ half *)y + offset, blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)z + offset, blockLength);

        pipe.InitBuffer(inQueueX1, BUFFER_NUM, TILE_LEN * sizeof(half));
        pipe.InitBuffer(inQueueX2, BUFFER_NUM, TILE_LEN * sizeof(half));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, TILE_LEN * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        if (blockLength == 0) {
            return;
        }
        int32_t loopCount = (blockLength + TILE_LEN - 1) / TILE_LEN;
        for (int32_t i = 0; i < loopCount; ++i) {
            int32_t len = (i == loopCount - 1) ? (int32_t)(blockLength - i * TILE_LEN) : TILE_LEN;
            CopyIn(i, len);
            Compute(len);
            CopyOut(i, len);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t idx, int32_t len)
    {
        LocalTensor<half> x1Local = inQueueX1.AllocTensor<half>();
        LocalTensor<half> x2Local = inQueueX2.AllocTensor<half>();
        DataCopy(x1Local, x1Gm[idx * TILE_LEN], len);
        DataCopy(x2Local, x2Gm[idx * TILE_LEN], len);
        inQueueX1.EnQue(x1Local);
        inQueueX2.EnQue(x2Local);
    }

    __aicore__ inline void Compute(int32_t len)
    {
        LocalTensor<half> x1Local = inQueueX1.DeQue<half>();
        LocalTensor<half> x2Local = inQueueX2.DeQue<half>();
        LocalTensor<half> yLocal  = outQueueY.AllocTensor<half>();
        Add(yLocal, x1Local, x2Local, len);
        outQueueY.EnQue(yLocal);
        inQueueX1.FreeTensor(x1Local);
        inQueueX2.FreeTensor(x2Local);
    }

    __aicore__ inline void CopyOut(int32_t idx, int32_t len)
    {
        LocalTensor<half> yLocal = outQueueY.DeQue<half>();
        DataCopy(yGm[idx * TILE_LEN], yLocal, len);
        outQueueY.FreeTensor(yLocal);
    }

    TPipe pipe;
    TQue<QuePosition::VECIN,  BUFFER_NUM> inQueueX1;
    TQue<QuePosition::VECIN,  BUFFER_NUM> inQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    GlobalTensor<half> x1Gm, x2Gm, yGm;
    uint32_t blockLength = 0;
};

// 算子入口: 由框架调度, 每个核调一次
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    // device 侧: GET_TILING_DATA 由构建系统生成, 从 tiling 指针解出结构体
    // CPU 仿真侧: 没有这个宏, 手动强转
#if defined(ASCENDC_CPU_DEBUG)
    AddCustomTilingData &tilingData = *reinterpret_cast<AddCustomTilingData *>(tiling);
#else
    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);
#endif

    KernelAddCustom op;
    op.Init(x, y, z, tilingData.size);
    op.Process();
}

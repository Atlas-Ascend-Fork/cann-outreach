#include "kernel_operator.h"
#include "add_custom_tiling.h"  // op_host 下的 tiling 头文件（编译时通过 -I op_host 引入）

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;  // double buffer，隐藏搬运时延

// add_custom 算子 Kernel 侧实现：z = x + y（float16, ND）
// 采用 Vector 分治（Tiling）流水：CopyIn -> Compute -> CopyOut
class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling)
    {
        GET_TILING_DATA(tilingData, tiling);
        totalLength = tilingData.totalLength;
        tileNum = tilingData.tileNum;
        blockLength = totalLength / tileNum;  // 每块的元素个数

        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x), totalLength);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y), totalLength);
        zGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(z), totalLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, blockLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, blockLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, blockLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        for (int32_t i = 0; i < tileNum; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        DataCopy(xLocal, xGm[progress * blockLength], blockLength);
        DataCopy(yLocal, yGm[progress * blockLength], blockLength);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        // 逐元素加法：z = x + y
        Add(zLocal, xLocal, yLocal, blockLength);

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[progress * blockLength], zLocal, blockLength);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    GlobalTensor<half> zGm;

    uint32_t totalLength = 0;  // 总元素个数
    uint32_t blockLength = 0;  // 单块元素个数
    uint32_t tileNum = 0;      // 分块次数
};

// Kernel 入口：x、y 为输入，z 为输出，workspace、tiling 为固定约定的入参
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    KernelAdd op;
    op.Init(x, y, z, tiling);
    op.Process();
}

/**
 * add_custom 算子：对两个输入张量 x、y 执行逐元素加法，返回 z = x + y。
 * Shape: [N2, N1]（2 维），数据类型：float16，数据格式：ND。
 *
 * 本文件同时包含：
 *   1. Kernel 侧实现（KernelAdd 类 + add_custom 入口）；
 *   2. Host 侧 Tiling 计算（ComputeTiling）；
 *   3. Host 侧算子调用入口（add_custom_do）与 CPU 调试入口。
 *
 * 注意：DataCopy 要求搬运长度按 32 字节对齐（half 下即 16 个元素），
 *       tileLength 已按 16 对齐；若 blockLength 有余数，由每个核的
 *       部分块（remain）处理，部分块长度同样按 16 对齐（host 侧负责补齐）。
 */

#include "kernel_operator.h"
#include "../op_host/add_custom_tiling.h"

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                const AddCustomTilingData &tiling)
    {
        this->blockLength = tiling.tileNum * tiling.tileLength + tiling.remain;
        this->tileNum = tiling.tileNum;
        this->tileLength = tiling.tileLength;
        this->remain = tiling.remain;
        ASSERT(tileNum != 0);
        ASSERT(tileLength != 0);
        ASSERT(blockLength != 0);

        // 每个核只处理自己负责的一段（按 blockIdx 偏移）
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x) + GetBlockIdx() * blockLength,
                            blockLength);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y) + GetBlockIdx() * blockLength,
                            blockLength);
        zGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(z) + GetBlockIdx() * blockLength,
                            blockLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        for (int32_t i = 0; i < tileNum; i++) {
            CopyIn(i, tileLength);
            Compute(tileLength);
            CopyOut(i, tileLength);
        }
        // 尾部部分块：处理不能整除 tileLength 的余数元素
        if (remain > 0) {
            CopyIn(tileNum, remain);
            Compute(remain);
            CopyOut(tileNum, remain);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress, uint32_t len)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        DataCopy(xLocal, xGm[progress * tileLength], len);
        DataCopy(yLocal, yGm[progress * tileLength], len);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(uint32_t len)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        // 逐元素相加：z = x + y
        Add(zLocal, xLocal, yLocal, len);

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress, uint32_t len)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[progress * tileLength], zLocal, len);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    GlobalTensor<half> xGm, yGm, zGm;

    uint32_t blockLength; // 每个核处理的元素总数
    uint32_t tileNum;     // 每个核的满块次数
    uint32_t tileLength;  // 每块的元素数
    uint32_t remain;      // 尾部部分块的元素数
};

/**
 * Kernel 侧入口：z = x + y
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 __gm__ AddCustomTilingData *tiling)
{
    KernelAdd op;
    op.Init(x, y, z, *tiling);
    op.Process();
}

#ifdef ASCENDC_CPU_DEBUG
// CPU 调试入口：可在 x86 环境下验证逻辑正确性（单核执行）
int32_t add_custom_cpu_debug(uint32_t N2, uint32_t N1, half *x, half *y, half *z)
{
    AddCustomTilingData tiling;
    tiling.totalLength = N2 * N1;
    tiling.blockDim = 1; // CPU 调试固定单核
    tiling.tileNum = (tiling.totalLength + TILE_MAX_ELEM - 1) / TILE_MAX_ELEM;
    tiling.tileLength = tiling.totalLength / tiling.tileNum / ALIGN_NUM * ALIGN_NUM;
    tiling.remain = tiling.totalLength - tiling.tileNum * tiling.tileLength;

    KernelAdd op;
    op.Init(reinterpret_cast<GM_ADDR>(x), reinterpret_cast<GM_ADDR>(y),
            reinterpret_cast<GM_ADDR>(z), tiling);
    op.Process();
    return 0;
}
#else
#include "acl/acl.h"

/**
 * Host 侧 Tiling 计算：
 *   - blockLength 按核数均分，尾部余数并入部分块；
 *   - tileLength 与 remain 均按 ALIGN_NUM（16 元素 = 32B）对齐，
 *     host 侧需保证输入张量内存按此补齐（ND 常规形状天然满足）。
 */
static void ComputeTiling(uint32_t totalLength, uint32_t coreNum, AddCustomTilingData &tiling)
{
    // 具体算法见 op_host/add_custom_tiling.h 的 AddCustomComputeTiling（与 main.cpp 共用一份）
    AddCustomComputeTiling(totalLength, coreNum, tiling);
}

/**
 * Host 侧算子调用入口：z = x + y，shape 为 [N2, N1]
 */
extern "C" uint32_t add_custom_do(uint32_t coreNum, void *stream,
                                  uint32_t N2, uint32_t N1, void *x, void *y, void *z)
{
    AddCustomTilingData tiling;
    ComputeTiling(N2 * N1, coreNum, tiling);

    // 将 tiling 数据拷贝到设备侧后启动核函数
    AddCustomTilingData *tilingDev = nullptr;
    aclrtMalloc((void **)&tilingDev, sizeof(AddCustomTilingData), ACL_MEM_MALLOC_NORMAL_ONLY);
    aclrtMemcpy(tilingDev, sizeof(AddCustomTilingData), &tiling,
                sizeof(AddCustomTilingData), ACL_MEMCPY_HOST_TO_DEVICE);

    add_custom(tiling.blockDim, nullptr, nullptr, stream, x, y, z, tilingDev);
    return 0;
}
#endif // ASCENDC_CPU_DEBUG

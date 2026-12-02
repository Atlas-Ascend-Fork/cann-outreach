/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Kernel 侧实现（Ascend C，AI Core 向量）
 *
 * z = x + y，逐元素加法
 *   x, y: 输入，2 维 ND [N2, N1]，float16
 *   z:    输出，2 维 ND [N2, N1]，float16
 *
 * 设计要点：
 *   - ND 格式数据连续存放，按总元素数 totalLength = N2 * N1 直接计算
 *   - 多核切分：每个 AI Core 负责 ceil(totalLength / GetBlockNum()) 个元素
 *   - 核内分块：分 tileNum 块，块长 tileLength = ceil(singleCoreSize / tileNum)
 *   - TQue 双缓冲（BUFFER_NUM = 2），GM<->UB 搬运与向量计算流水线化
 *   - 支持任意 2D shape，非整除尾部由最后一块处理
 *   - 此处数据类型固定 float16（与 Host 原型注册的 DT_FLOAT16 一致）；
 *     将来扩展多数据类型时，可改用 DTYPE_X / DTYPE_Y / DTYPE_Z 编译期宏方案
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;  // 双缓冲份数

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    __aicore__ inline void Init(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z,
                                uint32_t totalLength, uint32_t tileNum)
    {
        ascendc_assert(GetBlockNum() != 0, "block num can not be zero.\n");
        ascendc_assert(tileNum != 0, "tile num can not be zero.\n");
        this->totalLength = totalLength;
        this->tileNum = tileNum;

        xGm.SetGlobalBuffer((__gm__ __half *)x);
        yGm.SetGlobalBuffer((__gm__ __half *)y);
        zGm.SetGlobalBuffer((__gm__ __half *)z);

        // 本核负责的元素数（向上取整），每块元素数
        singleCoreSize = (totalLength + GetBlockNum() - 1) / GetBlockNum();
        tileLength = (singleCoreSize + tileNum - 1) / tileNum;

        // 每个队列 BUFFER_NUM 份缓冲，块长 tileLength
        pipe.InitBuffer(xQueue, BUFFER_NUM, tileLength * sizeof(__half));
        pipe.InitBuffer(yQueue, BUFFER_NUM, tileLength * sizeof(__half));
        pipe.InitBuffer(zQueue, BUFFER_NUM, tileLength * sizeof(__half));
    }

    __aicore__ inline void Process()
    {
        uint32_t coreOffset = singleCoreSize * GetBlockIdx();
        if (coreOffset >= totalLength) {
            return;  // 总数据量小于核数时，本核无数据
        }
        uint32_t coreSize = (singleCoreSize < totalLength - coreOffset)
            ? singleCoreSize
            : (totalLength - coreOffset);

        // 本核数据分块处理，最后一块为尾部
        uint32_t tileCount = (coreSize + tileLength - 1) / tileLength;
        for (uint32_t i = 0; i < tileCount; i++) {
            uint32_t offset = coreOffset + i * tileLength;
            uint32_t curLength = (tileLength < coreSize - i * tileLength)
                ? tileLength
                : (coreSize - i * tileLength);
            CopyIn(offset, curLength);
            Compute(curLength);
            CopyOut(offset, curLength);
        }
    }

private:
    // GM -> UB：搬入本块输入数据
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t length)
    {
        LocalTensor<__half> xLocal = xQueue.AllocTensor<__half>();
        LocalTensor<__half> yLocal = yQueue.AllocTensor<__half>();
        DataCopy(xLocal, xGm[offset], length);
        DataCopy(yLocal, yGm[offset], length);
        xQueue.EnQue(xLocal);
        yQueue.EnQue(yLocal);
    }

    // 计算：z = x + y（逐元素）
    __aicore__ inline void Compute(uint32_t length)
    {
        LocalTensor<__half> xLocal = xQueue.DeQue<__half>();
        LocalTensor<__half> yLocal = yQueue.DeQue<__half>();
        LocalTensor<__half> zLocal = zQueue.AllocTensor<__half>();

        Add(zLocal, xLocal, yLocal, length);

        zQueue.EnQue(zLocal);
        xQueue.FreeTensor(xLocal);
        yQueue.FreeTensor(yLocal);
    }

    // UB -> GM：写回结果
    __aicore__ inline void CopyOut(uint32_t offset, uint32_t length)
    {
        LocalTensor<__half> zLocal = zQueue.DeQue<__half>();
        DataCopy(zGm[offset], zLocal, length);
        zQueue.FreeTensor(zLocal);
    }

    TPipe pipe;
    TQue<TPosition::VECIN, BUFFER_NUM> xQueue;
    TQue<TPosition::VECIN, BUFFER_NUM> yQueue;
    TQue<TPosition::VECOUT, BUFFER_NUM> zQueue;
    GlobalTensor<__half> xGm;
    GlobalTensor<__half> yGm;
    GlobalTensor<__half> zGm;
    uint32_t totalLength = 0;
    uint32_t tileNum = 0;
    uint32_t singleCoreSize = 0;  // 本核负责元素数（向上取整）
    uint32_t tileLength = 0;      // 每块元素数
};

extern "C" __global__ __aicore__ void add_custom(__gm__ uint8_t *x, __gm__ uint8_t *y,
                                                  __gm__ uint8_t *z, __gm__ uint8_t *workspace,
                                                  __gm__ uint8_t *tiling)
{
    InitSocState();

    REGISTER_TILING_DEFAULT(AddCustomTilingData);  // 注册 TilingData 结构体类型
    GET_TILING_DATA(tilingData, tiling);           // 反序列化 tiling 参数为结构体实例

    KernelAdd op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();

    PipeBarrier<PIPE_ALL>();
}

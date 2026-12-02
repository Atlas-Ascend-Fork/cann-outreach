/**
 * @file add_custom.cpp
 * @brief AscendC 自定义算子 add_custom 的 Kernel（设备端）实现。
 *
 * 算子功能：z = x + y（逐元素加法）。
 *   输入 x、y：float16（fp16），2D 张量 [N2, N1]，FORMAT_ND
 *   输出 z   ：float16（fp16），与输入同 shape，FORMAT_ND
 *
 * 编程范式：矢量（Vector）算子三级流水 —— CopyIn（搬入）/ Compute（计算）/ CopyOut（搬出），
 *          使用 TPipe + TQue 队列 + GlobalTensor / LocalTensor 完成数据搬运与流水同步，
 *          采用双缓冲（BUFFER_NUM = 2）使搬运与计算重叠执行。
 *
 * 数据切分策略：将 2D 张量视为连续元素序列（总长 totalLength = N2 * N1），
 *          在 GetBlockNum() 个 AICore 间做一维均分，每个核再切分为 tileNum * BUFFER_NUM 个 tile。
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

// DTYPE_X / DTYPE_Y / DTYPE_Z 由 CANN 工程化构建系统根据 Host 端原型注册的数据类型自动生成。
// 本算子输入输出均为 float16，对应 AscendC 的 half 类型。
// 此处提供 fallback 定义，使脱离 CANN 构建系统单独编译时也可用（与 CANN 生成值一致，不冲突）。
#ifndef DTYPE_X
#define DTYPE_X half
#endif
#ifndef DTYPE_Y
#define DTYPE_Y half
#endif
#ifndef DTYPE_Z
#define DTYPE_Z half
#endif

constexpr int32_t BUFFER_NUM = 2;  // 双缓冲数，用于搬运与计算的重叠流水

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    /**
     * 初始化：计算本核数据量与分块数，设置 GM 地址与 UB 队列缓冲。
     * @param x, y, z          输入 / 输出在 Global Memory 上的基地址
     * @param totalLength      输入张量总元素个数
     * @param tileNum          每个核上总计算数据分块个数
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength, uint32_t tileNum)
    {
        ASSERT(GetBlockNum() != 0, "block dim can not be zero!");
        ASSERT(tileNum != 0, "tile num can not be zero!");

        // 本核数据量 = 总长 / 核数；本核分块数 = tileNum；单块大小 = 本核数据量 / 分块数 / 双缓冲数
        this->blockLength = totalLength / GetBlockNum();
        this->tileNum = tileNum;
        this->tileLength = this->blockLength / tileNum / BUFFER_NUM;
        ASSERT(this->tileLength != 0, "tile length can not be zero!");

        // 设置本核在 GM 上的起始地址与长度（按核下标做偏移）
        xGm.SetGlobalBuffer((__gm__ DTYPE_X *)x + this->blockLength * GetBlockIdx(), this->blockLength);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y *)y + this->blockLength * GetBlockIdx(), this->blockLength);
        zGm.SetGlobalBuffer((__gm__ DTYPE_Z *)z + this->blockLength * GetBlockIdx(), this->blockLength);

        // 通过 Pipe 对象为输入 / 输出队列分配 UB（片上统一缓存）缓冲
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(DTYPE_X));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileLength * sizeof(DTYPE_Y));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileLength * sizeof(DTYPE_Z));
    }

    /**
     * 核心处理：按 tileNum * BUFFER_NUM 次循环执行三级流水。
     */
    __aicore__ inline void Process()
    {
        int32_t loopCount = this->tileNum * BUFFER_NUM;
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    // 搬入：Global Memory -> UB 队列
    __aicore__ inline void CopyIn(int32_t progress)
    {
        LocalTensor<DTYPE_X> xLocal = inQueueX.AllocTensor<DTYPE_X>();
        LocalTensor<DTYPE_Y> yLocal = inQueueY.AllocTensor<DTYPE_Y>();
        DataCopy(xLocal, xGm[progress * this->tileLength], this->tileLength);
        DataCopy(yLocal, yGm[progress * this->tileLength], this->tileLength);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    // 计算：z = x + y
    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<DTYPE_X> xLocal = inQueueX.DeQue<DTYPE_X>();
        LocalTensor<DTYPE_Y> yLocal = inQueueY.DeQue<DTYPE_Y>();
        LocalTensor<DTYPE_Z> zLocal = outQueueZ.AllocTensor<DTYPE_Z>();
        Add(zLocal, xLocal, yLocal, this->tileLength);
        outQueueZ.EnQue<DTYPE_Z>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    // 搬出：UB 队列 -> Global Memory
    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<DTYPE_Z> zLocal = outQueueZ.DeQue<DTYPE_Z>();
        DataCopy(zGm[progress * this->tileLength], zLocal, this->tileLength);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;                                                 // Pipe 内存管理对象
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;    // 输入队列（VECIN）
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;            // 输出队列（VECOUT）
    GlobalTensor<DTYPE_X> xGm;                                  // 输入 x 的 GM 张量
    GlobalTensor<DTYPE_Y> yGm;                                  // 输入 y 的 GM 张量
    GlobalTensor<DTYPE_Z> zGm;                                  // 输出 z 的 GM 张量
    uint32_t blockLength;                                       // 每个核上总计算数据量
    uint32_t tileNum;                                           // 每个核上分块个数
    uint32_t tileLength;                                        // 每个分块大小（元素个数）
};

/**
 * 算子 Kernel 入口。
 * 参数顺序遵循框架约定：输入(x, y)、输出(z)、workspace、tiling，不可调整。
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    // 注册并获取 Host 侧写入的 Tiling 参数
    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);

    KernelAdd op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();
}

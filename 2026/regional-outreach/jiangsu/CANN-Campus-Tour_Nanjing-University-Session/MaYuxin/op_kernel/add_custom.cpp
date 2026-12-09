/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Kernel 侧实现（Ascend C）
 *
 * 功能：对两个输入张量 x、y 执行逐元素加法，z = x + y。
 * 规格：2 维 [N2, N1]，数据类型 float16，数据格式 ND。
 *
 * 实现说明：
 *  - 数据从 GM 按块搬入 UB，在 UB 中完成矢量加法，再搬回 GM。
 *  - 采用「多核并行 + 双缓冲（BUFFER_NUM=2）」三级流水（CopyIn / Compute / CopyOut）。
 *  - 每个核处理的数据按固定块大小 tileSize 切分，最后一块为尾块（大小 <= tileSize）。
 *    每块按实际大小 curSize 拷贝/计算，保证任意形状均不越界、不丢数据。
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

namespace {
constexpr int32_t BUFFER_NUM = 2;  // 双缓冲，需与 op_host/add_custom.cpp 中的 BUFFER_NUM 保持一致
}  // namespace

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    /**
     * @brief 初始化：设置各核的 GM 地址，并按块大小分配片上缓冲。
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                uint32_t totalLength, uint32_t coreNum,
                                uint32_t tileSize, uint32_t tileNum)
    {
        this->blockLength = totalLength / coreNum;  // 每个核处理的数据量
        this->tileSize = tileSize;                  // 每块元素数
        this->tileNum = tileNum;                    // 每个核的块数（含尾块）

        // 多核切分：当前核对应的全局数据起始偏移
        uint32_t offset = this->blockLength * static_cast<uint32_t>(AscendC::GetBlockIdx());
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x) + offset, this->blockLength);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y) + offset, this->blockLength);
        zGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(z) + offset, this->blockLength);

        // 通过 TPipe 为输入/输出队列分配片上缓冲（单位：字节）
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileSize * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileSize * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileSize * sizeof(half));
    }

    /**
     * @brief 核心处理：对每个核的数据逐块完成 搬入-计算-搬出 流水。
     */
    __aicore__ inline void Process()
    {
        for (uint32_t i = 0; i < this->tileNum; ++i) {
            // 尾块处理：最后一块的实际大小可能小于 tileSize
            uint32_t curSize = (i < this->tileNum - 1) ? this->tileSize
                                                       : (this->blockLength - (this->tileNum - 1) * this->tileSize);
            CopyIn(i, curSize);
            Compute(curSize);
            CopyOut(i, curSize);
        }
    }

private:
    // 搬入：将第 i 块从 GM 拷贝到 UB，并加入 VECIN 队列
    __aicore__ inline void CopyIn(uint32_t i, uint32_t size)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        DataCopy(xLocal, xGm[i * this->tileSize], size);
        DataCopy(yLocal, yGm[i * this->tileSize], size);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    // 计算：取出输入，执行逐元素加法 z = x + y，结果入 VECOUT 队列
    __aicore__ inline void Compute(uint32_t size)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();
        Add(zLocal, xLocal, yLocal, size);
        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    // 搬出：将第 i 块的结果从 UB 拷贝回 GM
    __aicore__ inline void CopyOut(uint32_t i, uint32_t size)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[i * this->tileSize], zLocal, size);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;                                                          // 片上内存管理对象
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;             // 输入数据队列
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;                     // 输出数据队列
    GlobalTensor<half> xGm, yGm, zGm;                                   // 全局内存张量
    uint32_t blockLength = 0;  // 每个核处理的数据量
    uint32_t tileSize = 0;     // 每块元素数
    uint32_t tileNum = 0;      // 每个核的块数（含尾块）
};

/**
 * @brief 核函数入口。x、y 为输入，z 为输出，workspace 未使用，tiling 为 Host 侧切分参数。
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tiling_data, tiling);
    KernelAdd op;
    op.Init(x, y, z, tiling_data.totalLength, tiling_data.coreNum,
            tiling_data.tileSize, tiling_data.tileNum);
    op.Process();
}

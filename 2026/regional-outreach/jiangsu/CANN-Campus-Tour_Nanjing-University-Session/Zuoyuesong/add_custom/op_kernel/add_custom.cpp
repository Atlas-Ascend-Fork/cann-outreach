/**
 * add_custom.cpp
 *
 * AddCustom 算子核函数实现（Ascend C 编程语言）
 * 算子定义：z = x + y，逐元素加法
 *   - 输入 x、y：2 维张量，shape [N2, N1]，数据类型 float16，数据格式 ND
 *   - 输出 z：与 x 相同的 shape / 数据类型 / 数据格式
 *
 * 实现策略：
 *   - 多核并行：totalLength 均分到 GetBlockNum() 个核，
 *     前 totalLength % GetBlockNum() 个核各多承担 1 个元素；
 *   - 核内切块：每核数据再按 tileLength 个元素切块，
 *     最后一块处理尾部（可以短于 tileLength）；
 *   - 流水线：VECIN / VECOUT 双缓冲（BUFFER_NUM = 2），
 *     三个阶段 CopyIn -> Compute -> CopyOut；
 *   - 数据搬运：使用 DataCopyPad（GM 侧地址无对齐约束），
 *     保证任意非对齐 shape 下的正确性；
 *   - 计算：直接以 half 精度调用 Add 接口，
 *     与 float16 加法的精度语义一致。
 */
#include <cstdint>
#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2; // 双缓冲的队列个数

// AddCustom 算子类：完成 z = x + y 的逐元素加法
class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    /**
     * 初始化函数，完成内存初始化相关工作
     * @param x           输入 x 在 Global Memory 上的地址
     * @param y           输入 y 在 Global Memory 上的地址
     * @param z           输出 z 在 Global Memory 上的地址
     * @param totalLength 总计算数据量（元素个数，x、y、z 同 shape）
     * @param tileLength  每个分块的大小（元素个数）
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength, uint32_t tileLength)
    {
        ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
        ASSERT(totalLength != 0 && "total length can not be zero!");
        ASSERT(tileLength != 0 && "tile length can not be zero!");
        this->tileLength = tileLength;

        // 总数据均分到 GetBlockNum() 个核：每核基础量为 coreBaseLen，
        // 前 coreRemain 个核各多承担 1 个元素
        uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        this->coreBaseLen = totalLength / GetBlockNum();
        this->coreRemain = totalLength % GetBlockNum();
        this->coreLen = this->coreBaseLen + (blockIdx < this->coreRemain ? 1 : 0);
        // 本核数据在全量数据中的起始元素索引
        this->coreOffset = this->coreBaseLen * blockIdx +
                           (blockIdx < this->coreRemain ? blockIdx : this->coreRemain);
        // 本核数据切分成的块数（最后一块处理尾部）
        this->tileCount = static_cast<int32_t>((this->coreLen + tileLength - 1) / tileLength);

        // 获取当前核的起始索引
        xGm.SetGlobalBuffer((__gm__ half*)x + this->coreOffset, this->coreLen);
        yGm.SetGlobalBuffer((__gm__ half*)y + this->coreOffset, this->coreLen);
        zGm.SetGlobalBuffer((__gm__ half*)z + this->coreOffset, this->coreLen);

        // 通过Pipe内存管理对象为输入输出Queue分配内存（单位：字节）
        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, tileLength * sizeof(half));
    }

    // 核心处理函数，实现“搬入、计算、搬出”的三级流水
    __aicore__ inline void Process()
    {
        if (this->coreLen == 0) {
            return;
        }
        for (int32_t i = 0; i < this->tileCount; i++) {
            uint32_t offset = static_cast<uint32_t>(i) * this->tileLength;
            // 最后一块可能短于 tileLength（尾部处理）
            uint32_t len = (i == this->tileCount - 1) ? (this->coreLen - offset) : this->tileLength;
            CopyIn(offset, len);
            Compute(len);
            CopyOut(offset, len);
        }
    }

private:
    // 搬入函数，完成 CopyIn 阶段的处理，被核心 Process 函数调用
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t len)
    {
        // 从Queue中分配输入Tensor
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        // DataCopyPad 参数：单次搬运 1 块，块长 len * sizeof(half) 字节
        // （GM 侧起始地址无对齐约束，支持非对齐搬运）
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(len * sizeof(half)), 0, 0, 0};
        DataCopyPadExtParams<half> padParams{false, 0, 0, 0};
        // 将GlobalTensor数据拷贝到LocalTensor
        DataCopyPad(xLocal, xGm[offset], copyParams, padParams);
        DataCopyPad(yLocal, yGm[offset], copyParams, padParams);
        // 将LocalTensor放入VECIN（矢量搬入逻辑位置）的Queue中
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    // 计算函数，完成 Compute 阶段的处理，被核心 Process 函数调用
    __aicore__ inline void Compute(uint32_t len)
    {
        // 将Tensor从队列中取出
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        // 从Queue中分配输出Tensor
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();
        // 调用Add接口进行逐元素加法计算
        Add(zLocal, xLocal, yLocal, len);
        // 将计算结果LocalTensor放入VECOUT队列
        outQueueZ.EnQue<half>(zLocal);
        // 释放输入Tensor
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    // 搬出函数，完成 CopyOut 阶段的处理，被核心 Process 函数调用
    __aicore__ inline void CopyOut(uint32_t offset, uint32_t len)
    {
        // 从VECOUT队列中取出输出Tensor
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        // 将输出Tensor拷贝到GlobalTensor（GM 侧目的地址无对齐约束）
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(len * sizeof(half)), 0, 0, 0};
        DataCopyPad(zGm[offset], zLocal, copyParams);
        // 释放不再使用的LocalTensor
        outQueueZ.FreeTensor(zLocal);
    }

private:
    // Pipe内存管理对象
    TPipe pipe;
    // 输入数据Queue队列管理对象，QuePosition为VECIN
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;
    // 输出数据Queue队列管理对象，QuePosition为VECOUT
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    // 管理输入输出Global Memory地址的对象，其中xGm、yGm为输入，zGm为输出
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    GlobalTensor<half> zGm;
    // 每核基础数据量（元素个数）
    uint32_t coreBaseLen;
    // 前 coreRemain 个核各多处理 1 个元素
    uint32_t coreRemain;
    // 本核处理的总元素个数
    uint32_t coreLen;
    // 本核数据在全量数据中的起始元素索引
    uint32_t coreOffset;
    // 每个分块的大小（元素个数）
    uint32_t tileLength;
    // 本核数据切分成的块数
    int32_t tileCount;
};

/**
 * AddCustom 算子核函数入口
 * @param x         输入 x 在 Global Memory 上的地址
 * @param y         输入 y 在 Global Memory 上的地址
 * @param z         输出 z 在 Global Memory 上的地址
 * @param workspace 保留工作空间
 * @param tiling    Host 侧传入的 Tiling 参数地址
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace,
                                                 GM_ADDR tiling)
{
    // 获取Host侧传入的Tiling参数
    GET_TILING_DATA(tilingData, tiling);
    // 初始化算子类
    KernelAdd op;
    // 算子类的初始化函数，完成内存初始化相关工作
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileLength);
    if (TILING_KEY_IS(1)) {
        // 完成算子实现的核心逻辑
        op.Process();
    }
}

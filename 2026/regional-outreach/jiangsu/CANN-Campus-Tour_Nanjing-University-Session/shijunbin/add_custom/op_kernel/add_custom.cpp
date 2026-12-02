// add_custom算子核函数实现
// 功能：对两个输入张量x、y执行逐元素加法，输出z = x + y
// 输入/输出：float16，ND格式，2维shape [N2, N1]
#include "kernel_operator.h"

using namespace AscendC;

// Queue深度，双缓冲提升流水效率
constexpr int32_t BUFFER_NUM = 2;

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    // 初始化函数，完成内存初始化相关操作
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength, uint32_t tileNum)
    {
        // 每个核上分配的数据量（向上取整，保证所有数据都能被覆盖）
        this->blockLength = (totalLength + AscendC::GetBlockNum() - 1) / AscendC::GetBlockNum();
        // 当前核处理的数据在GM中的起始偏移
        this->blockOffset = this->blockLength * AscendC::GetBlockIdx();
        // 当前核实际需要处理的数据量（最后一个核可能不足blockLength）
        if (totalLength > this->blockOffset) {
            uint32_t remain = totalLength - this->blockOffset;
            this->realLength = remain < this->blockLength ? remain : this->blockLength;
        } else {
            this->realLength = 0;
        }
        this->tileNum = tileNum;
        // 每个分块的数据量
        this->tileLength = this->blockLength / (this->tileNum * BUFFER_NUM);
        if (this->tileLength == 0) {
            this->tileLength = 1;
        }

        // 获取当前核的起始地址
        xGm.SetGlobalBuffer((__gm__ DTYPE_X *)x + this->blockOffset, this->realLength);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y *)y + this->blockOffset, this->realLength);
        zGm.SetGlobalBuffer((__gm__ DTYPE_Z *)z + this->blockOffset, this->realLength);
        // 通过Pipe内存管理对象为输入输出Queue分配内存
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(DTYPE_X));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileLength * sizeof(DTYPE_Y));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileLength * sizeof(DTYPE_Z));
    }

    // 核心处理函数，调用CopyIn/Compute/CopyOut完成矢量算子的三级流水操作
    __aicore__ inline void Process()
    {
        // 当前核的完整分块数量，以及末尾不足一个分块的数据量
        uint32_t tileCount = this->realLength / this->tileLength;
        uint32_t lastTileLength = this->realLength % this->tileLength;

        for (uint32_t i = 0; i < tileCount; i++) {
            CopyIn(i, this->tileLength);
            Compute(i, this->tileLength);
            CopyOut(i, this->tileLength);
        }
        // 处理末尾不足一个分块的数据
        if (lastTileLength > 0) {
            CopyIn(tileCount, lastTileLength);
            Compute(tileCount, lastTileLength);
            CopyOut(tileCount, lastTileLength);
        }
    }

private:
    // 搬入函数，完成CopyIn阶段的处理，被核心Process函数调用
    __aicore__ inline void CopyIn(uint32_t progress, uint32_t length)
    {
        // 从Queue中分配输入Tensor
        LocalTensor<DTYPE_X> xLocal = inQueueX.AllocTensor<DTYPE_X>();
        LocalTensor<DTYPE_Y> yLocal = inQueueY.AllocTensor<DTYPE_Y>();
        // 将GlobalTensor数据拷贝到LocalTensor
        DataCopy(xLocal, xGm[progress * this->tileLength], length);
        DataCopy(yLocal, yGm[progress * this->tileLength], length);
        // 将LocalTensor放入VECIN的Queue中
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    // 计算函数，完成Compute阶段的处理，被核心Process函数调用
    __aicore__ inline void Compute(uint32_t progress, uint32_t length)
    {
        // 将Tensor从队列中取出，用于后续计算
        LocalTensor<DTYPE_X> xLocal = inQueueX.DeQue<DTYPE_X>();
        LocalTensor<DTYPE_Y> yLocal = inQueueY.DeQue<DTYPE_Y>();
        // 从Queue中分配输出Tensor
        LocalTensor<DTYPE_Z> zLocal = outQueueZ.AllocTensor<DTYPE_Z>();
        // 调用Add接口执行逐元素加法z = x + y
        Add(zLocal, xLocal, yLocal, length);
        // 将计算结果LocalTensor放入VECOUT的Queue中
        outQueueZ.EnQue<DTYPE_Z>(zLocal);
        // 释放输入Tensor
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    // 搬出函数，完成CopyOut阶段的处理，被核心Process函数调用
    __aicore__ inline void CopyOut(uint32_t progress, uint32_t length)
    {
        // 从VECOUT的Queue中取出输出Tensor
        LocalTensor<DTYPE_Z> zLocal = outQueueZ.DeQue<DTYPE_Z>();
        // 将输出Tensor拷贝到GlobalTensor中
        DataCopy(zGm[progress * this->tileLength], zLocal, length);
        // 将不再使用的LocalTensor释放
        outQueueZ.FreeTensor(zLocal);
    }

private:
    // Pipe内存管理对象
    TPipe pipe;
    // 输入数据Queue队列管理对象，QuePosition为VECIN
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueY;
    // 输出数据Queue队列管理对象，QuePosition为VECOUT
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    // 管理输入输出Global Memory内存地址的对象，xGm、yGm为输入，zGm为输出
    GlobalTensor<DTYPE_X> xGm;
    GlobalTensor<DTYPE_Y> yGm;
    GlobalTensor<DTYPE_Z> zGm;
    // 每个核上分配的数据量
    uint32_t blockLength;
    // 当前核处理数据的起始偏移
    uint32_t blockOffset;
    // 当前核实际处理的数据量
    uint32_t realLength;
    // 每个核上总计算数据分块个数
    uint32_t tileNum;
    // 每个分块的数据量
    uint32_t tileLength;
};

// 核函数入口
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    // 获取Host侧传入的Tiling参数
    GET_TILING_DATA(tiling_data, tiling);
    // 初始化算子类
    KernelAdd op;
    // 算子类的初始化函数，完成内存初始化相关工作
    op.Init(x, y, z, tiling_data.totalLength, tiling_data.tileNum);
    // 完成算子实现的核心逻辑
    op.Process();
}

/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Kernel 侧实现
 *
 * 功能：对两个 2 维输入张量 x、y（float16 / ND 格式，Shape 为 [N2, N1]）
 *       执行逐元素加法，z = x + y，输出 z 与 x 同 Shape、同数据类型。
 *
 * 数据切分策略：
 *  - Host 侧通过 Tiling 下发 totalLength（总元素数）与 tileNum（每核分块数）；
 *  - Kernel 侧按 GetBlockNum() 个核均分数据（向上取整，保证总量不丢）；
 *  - 每核内再按 tile 分块，通过 TPipe/TQue 流水完成 GM -> UB -> 向量计算 -> GM；
 *  - 每核数据尾部不满一个 tile 时，Add 的"前 n 个数据"接口内部自动处理
 *    非对齐尾块（Counter 模式掩码），无需手工计算主块/尾块。
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1;

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                uint32_t totalLength, uint32_t tileNum)
    {
        this->totalLength = totalLength;
        this->tileNum = tileNum;
        this->blockLength = (totalLength + GetBlockNum() - 1) / GetBlockNum();
        this->tileLength = (this->blockLength + tileNum - 1) / tileNum;

        xGlobal.SetGlobalBuffer((__gm__ half *)x);
        yGlobal.SetGlobalBuffer((__gm__ half *)y);
        zGlobal.SetGlobalBuffer((__gm__ half *)z);

        pipe.InitBuffer(xQueue, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(yQueue, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(zQueue, BUFFER_NUM, this->tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        uint32_t coreOffset = this->blockLength * GetBlockIdx();
        uint32_t coreLength =
            (coreOffset + this->blockLength > this->totalLength)
                ? (this->totalLength - coreOffset)
                : this->blockLength;

        uint32_t offset = 0;
        uint32_t remain = coreLength;
        while (remain > 0) {
            uint32_t length = (remain >= this->tileLength) ? this->tileLength : remain;
            CopyIn(coreOffset + offset, length);
            Compute(length);
            CopyOut(coreOffset + offset, length);
            offset += length;
            remain -= length;
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t length)
    {
        LocalTensor<half> xLocal = xQueue.AllocTensor<half>();
        LocalTensor<half> yLocal = yQueue.AllocTensor<half>();
        DataCopy(xLocal, xGlobal[offset], length);
        DataCopy(yLocal, yGlobal[offset], length);
        xQueue.EnQue(xLocal);
        yQueue.EnQue(yLocal);
    }

    __aicore__ inline void Compute(uint32_t length)
    {
        LocalTensor<half> xLocal = xQueue.DeQue<half>();
        LocalTensor<half> yLocal = yQueue.DeQue<half>();
        LocalTensor<half> zLocal = zQueue.AllocTensor<half>();

        Add(zLocal, xLocal, yLocal, length);  // z = x + y，length 为元素个数

        zQueue.EnQue(zLocal);
        xQueue.FreeTensor(xLocal);
        yQueue.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t length)
    {
        LocalTensor<half> zLocal = zQueue.DeQue<half>();
        DataCopy(zGlobal[offset], zLocal, length);
        zQueue.FreeTensor(zLocal);
    }

    TPipe pipe;
    TQue<TPosition::VECIN, BUFFER_NUM> xQueue;
    TQue<TPosition::VECIN, BUFFER_NUM> yQueue;
    TQue<TPosition::VECOUT, BUFFER_NUM> zQueue;
    GlobalTensor<half> xGlobal;
    GlobalTensor<half> yGlobal;
    GlobalTensor<half> zGlobal;
    uint32_t totalLength;
    uint32_t tileNum;
    uint32_t blockLength;
    uint32_t tileLength;
};

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(AddCustomTilingData);  // 注册 TilingData 结构体类型
    GET_TILING_DATA(tilingData, tiling);           // 反序列化 tiling 参数为结构体实例

    KernelAdd op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();
}

/**
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 *
 * add_custom 算子核函数 (Kernel) —— Ascend C
 *
 * 功能  : 逐元素加法  z = x + y
 * 输入  : x, y   float16, ND, shape [N2, N1]
 * 输出  : z      float16, ND, shape [N2, N1]
 *
 * 说明  : ND 格式 2 维数据在内存中连续存放, 等价于 N2*N1 个元素的 flat 向量,
 *         因此按"总元素数"做核间 / 核内切分即可, 无需单独处理行列。
 * 并行  : 核间并行(GetBlockIdx) + 核内 tile 并行 + 双缓冲流水(BUFFER_NUM=2)
 */

#include "kernel_operator.h"
#include "add_custom_tiling.h"

using optiling::AddCustomTilingData;  // 将 Tiling 结构体引入当前作用域

namespace {
using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;  // 每队列缓冲份数(num=2 开启双缓冲, 实现流水重叠)

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    // 初始化: 计算切分参数 -> 设置本核 GlobalTensor 起点 -> 分配片上缓冲
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength, uint32_t tileNum)
    {
        this->totalLength = totalLength;
        this->tileNum = tileNum;
        if (tileNum == 0) {
            return;
        }
        // 本核处理长度(核间均分)
        this->blockLength = totalLength / GetBlockNum();
        // 本核再切 tileNum 块, 每块再分 BUFFER_NUM 份(双缓冲)
        this->tileLength = this->blockLength / tileNum / BUFFER_NUM;
        // 本核在全局数据中的起始 offset(核间并行)
        const uint32_t offset = this->blockLength * GetBlockIdx();
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x) + offset, this->blockLength);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y) + offset, this->blockLength);
        zGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(z) + offset, this->blockLength);
        // 片上缓冲分配(单位: 字节)
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileLength * sizeof(half));
    }

    // 主流程: CopyIn -> Compute -> CopyOut 三阶段流水
    __aicore__ inline void Process()
    {
        // 双缓冲, 循环次数翻倍
        const int32_t loopCount = this->tileNum * BUFFER_NUM;
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    // GM -> UB: 将输入从全局内存搬入向量输入队列
    __aicore__ inline void CopyIn(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        DataCopy(xLocal, xGm[progress * this->tileLength], this->tileLength);
        DataCopy(yLocal, yGm[progress * this->tileLength], this->tileLength);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    // 向量加法: z = x + y
    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();
        Add(zLocal, xLocal, yLocal, this->tileLength);
        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    // UB -> GM: 将计算结果从向量输出队列搬回全局内存
    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[progress * this->tileLength], zLocal, this->tileLength);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueY;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueueZ;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    GlobalTensor<half> zGm;
    uint32_t totalLength = 0;
    uint32_t blockLength = 0;
    uint32_t tileNum = 0;
    uint32_t tileLength = 0;
};
}  // namespace

// 算子核函数入口
// 注意: 参数顺序固定为 输入(x, y), 输出(z), workspace, tiling, 请勿调整
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace,
                                                 GM_ADDR tiling)
{
    // 反序列化 tiling 参数为 AddCustomTilingData 结构体
    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);

    KernelAdd op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();
}

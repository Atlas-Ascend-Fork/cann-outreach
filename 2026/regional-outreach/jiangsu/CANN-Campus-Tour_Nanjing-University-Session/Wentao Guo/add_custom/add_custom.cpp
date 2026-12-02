/**
 * @file add_custom.cpp
 * @brief Ascend C 算子实现：z = x + y（逐元素加法）
 *        Shape: 2D [N2, N1]，DataType: float16，Format: ND
 */
#include "kernel_operator.h"

using namespace AscendC;

// 单块最大处理字节数（32KB）
constexpr uint32_t MAX_CALC_BLOCK = 32 * 1024;

__aicore__ inline void AddBlock(const TQue<QuePosition::LOCAL_IN, MAX_CALC_BLOCK> &xQueue,
                                const TQue<QuePosition::LOCAL_IN, MAX_CALC_BLOCK> &yQueue,
                                TQue<QuePosition::LOCAL_OUT, MAX_CALC_BLOCK> &zQueue)
{
    // 在本地内存中为 x/y/z 张量分配内存
    __gm__ half *xLocal = xQueue.Alloc<half>();
    __gm__ half *yLocal = yQueue.Alloc<half>();
    __gm__ half *zLocal = zQueue.Alloc<half>();

    // 获取当前块元素个数
    uint32_t blockLen = xQueue.GetTensorDesc().GetBlockLength();

    // 将 x、y 张量从全局内存搬运到本地内存
    DataCopy(xLocal, xQueue.GetTensor(), blockLen);
    DataCopy(yLocal, yQueue.GetTensor(), blockLen);

    // 执行逐元素加法，结果写入本地内存 z（blockLen 须为 4 的倍数）
    Add(zLocal, xLocal, yLocal, blockLen);

    // 将结果 z 从本地内存搬回全局内存
    DataCopy(zQueue.GetTensor(), zLocal, blockLen);

    // 释放本地内存
    xQueue.Free(xLocal);
    yQueue.Free(yLocal);
    zQueue.Free(zLocal);
}

__aicore__ void AddCustom(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t n2, uint32_t n1)
{
    // 张量总元素个数
    uint32_t totalLen = n2 * n1;

    // 初始化 TPipe 管道
    TPipe pipe;

    // 设置 x/y/z 张量描述符的形状（2D [N2, N1]）
    TDesc<DataType::DT_FLOAT16, 2, {1, 1}> xDesc;
    xDesc.SetShape({n2, n1});
    TDesc<DataType::DT_FLOAT16, 2, {1, 1}> yDesc;
    yDesc.SetShape({n2, n1});
    TDesc<DataType::DT_FLOAT16, 2, {1, 1}> zDesc;
    zDesc.SetShape({n2, n1});

    // 在本地内存中为 x/y/z 张量分配队列
    TQue<QuePosition::LOCAL_IN, MAX_CALC_BLOCK> xQue((pipe, AscendC::QueType::QUE_IN));
    xQue.InitQue(xDesc, x, MAX_CALC_BLOCK, 0);
    TQue<QuePosition::LOCAL_IN, MAX_CALC_BLOCK> yQue((pipe, AscendC::QueType::QUE_IN));
    yQue.InitQue(yDesc, y, MAX_CALC_BLOCK, 0);
    TQue<QuePosition::LOCAL_OUT, MAX_CALC_BLOCK> zQue((pipe, AscendC::QueType::QUE_OUT));
    zQue.InitQue(zDesc, z, MAX_CALC_BLOCK, 0);

    // 计算块数（每块 16384 个 half 元素）
    uint32_t blockNum = (totalLen + 16383) / 16384;

    // 分块循环完成加法
    for (uint32_t i = 0; i < blockNum; i++) {
        // 入队
        (void)xQue.EnQue();
        (void)yQue.EnQue();
        (void)zQue.EnQue();

        // 执行块内加法
        AddBlock(xQue, yQue, zQue);

        // 出队
        (void)xQue.DeQue();
        (void)yQue.DeQue();
        (void)zQue.DeQue();
    }
}

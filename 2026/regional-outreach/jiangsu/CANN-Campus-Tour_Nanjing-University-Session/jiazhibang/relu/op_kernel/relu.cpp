// ============================================================================
// Relu Ascend C 内核实现
// 功能：y = max(x, 0)
// 数据：float16（half），ND 格式，4 维 shape [N4, N3, N2, N1]（展平为一维逐元素计算）
// 并行策略：数据按 AI Core 均分（余数归最后一个核），每核数据再按 tileNum 分块处理
// ============================================================================
#include "kernel_operator.h"
#include "relu_tiling.h"

using namespace AscendC;

class Relu {
public:
    __aicore__ inline Relu() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t totalLength, uint32_t tileNum);
    __aicore__ inline void Process();

private:
    TPipe pipe_;
    TQue<QuePosition::CC, 1> inQue_;
    TQue<QuePosition::CC, 1> outQue_;
    __gm__ half *x_;
    __gm__ half *y_;
    uint32_t coreStart_;  // 本核负责数据的起始元素下标（全局偏移）
    uint32_t coreLen_;    // 本核负责处理的元素个数
    uint32_t tileLen_;    // 每个分块（tile）的元素个数
};

__aicore__ inline void Relu::Init(GM_ADDR x, GM_ADDR y, uint32_t totalLength, uint32_t tileNum)
{
    pipe_.InitBuffer(inQue_, memory::PersistPolicy::HIGH);
    pipe_.InitBuffer(outQue_, memory::PersistPolicy::HIGH);
    x_ = (__gm__ half *)x;
    y_ = (__gm__ half *)y;

    ASSERT(GetBlockNum() != 0 && "block num can not be zero!");
    ASSERT(totalLength != 0 && "total length can not be zero!");

    // 1. 总数据量按 AI Core 均分，最后一个核承担余数
    uint32_t blockNum = GetBlockNum();
    uint32_t coreIdx = GetBlockIdx();
    uint32_t blockLength = totalLength / blockNum;
    coreStart_ = coreIdx * blockLength;
    coreLen_ = (coreIdx == blockNum - 1) ? (totalLength - coreStart_) : blockLength;

    // 2. 每核数据按 tileNum 切分为若干分块
    if (tileNum == 0) {
        tileNum = 1;
    }
    tileLen_ = (coreLen_ > 0) ? ((coreLen_ + tileNum - 1) / tileNum) : 0;
}

__aicore__ inline void Relu::Process()
{
    uint32_t remainCount = coreLen_;
    uint32_t offset = 0;
    while (remainCount > 0) {
        // 当前分块长度（末块取余数）
        uint32_t curTileLen = (tileLen_ > 0) ? ((remainCount > tileLen_) ? tileLen_ : remainCount) : remainCount;

        auto inTensor = inQue_.AllocTensor<half>();
        auto outTensor = outQue_.AllocTensor<half>();

        // 1. 输入数据 GM -> UB（同步搬运，保证计算前数据就绪）
        pipe_.CopyIn(inQue_, x_ + coreStart_ + offset, curTileLen * sizeof(half),
                     CopyMode::COPY_IN, SyncCopy::SYNC);
        // 2. 计算 relu：y = max(x, 0)
        for (uint32_t i = 0; i < curTileLen; i++) {
            outTensor[i] = (inTensor[i] > (half)0) ? inTensor[i] : (half)0;
        }
        // 3. 结果数据 UB -> GM（同步搬运）
        pipe_.CopyOut(outQue_, y_ + coreStart_ + offset, curTileLen * sizeof(half),
                      CopyMode::COPY_OUT, SyncCopy::SYNC);

        inQue_.FreeTensor(inTensor);
        outQue_.FreeTensor(outTensor);

        remainCount -= curTileLen;
        offset += curTileLen;
    }
}

// 核函数入口：参数顺序固定为“输入、输出、workspace、tiling”，不可调整
extern "C" __global__ __aicore__ void relu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    // 注册默认 TilingData 结构体（同时标识使用标准 C++ 语法定义 TilingData）
    REGISTER_TILING_DEFAULT(ReluTilingData);
    // 解析 host 侧传入的 Tiling 数据
    GET_TILING_DATA(tilingData, tiling);

    Relu op;
    op.Init(x, y, tilingData.totalLength, tilingData.tileNum);
    op.Process();
}

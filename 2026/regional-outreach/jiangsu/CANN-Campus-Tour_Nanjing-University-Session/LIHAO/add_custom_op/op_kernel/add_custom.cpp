/**
 * @file    add_custom.cpp
 * @brief   add_custom 算子 Kernel 侧实现
 *
 * 功能：对两个 float16 二维张量 x、y 执行逐元素加法，z = x + y。
 * 数据搬运采用 GM -> UB 的 CopyIn/CopyOut，计算使用 AscendC::Add 向量加法，
 * 每个 AI Core 按 Host 侧 Tiling 切分的连续区间内分块循环处理。
 */
#include "kernel_operator.h"

#include "add_custom.tiling"

using namespace AscendC;

/**
 * @brief add_custom 算子实现类
 */
class AddCustomOp {
public:
    __aicore__ inline AddCustomOp() {}

    /**
     * @brief 初始化 GM 缓冲、本地缓冲及本核处理区间
     *
     * @param[in]  x           输入张量 x 的 GM 地址
     * @param[in]  y           输入张量 y 的 GM 地址
     * @param[out] z           输出张量 z 的 GM 地址
     * @param[in]  baseLength  每个 AI Core 至少处理的元素个数
     * @param[in]  extraNum    前 extraNum 个 AI Core 额外多处理 1 个元素
     * @param[in]  tileLength  单次搬运/计算的最大元素个数
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                int32_t baseLength, int32_t extraNum, int32_t tileLength)
    {
        int32_t coreIdx = static_cast<int32_t>(blockIdx);
        // 本核负责的区间：[startIdx_, startIdx_ + coreLength_)
        coreLength_ = baseLength + (coreIdx < extraNum ? 1 : 0);
        int32_t extraOffset = (coreIdx < extraNum) ? coreIdx : extraNum;
        startIdx_ = coreIdx * baseLength + extraOffset;
        tileLength_ = tileLength;

        if (coreLength_ <= 0) {
            return;
        }
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x) + startIdx_, coreLength_);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y) + startIdx_, coreLength_);
        zGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(z) + startIdx_, coreLength_);

        // 分配 UB 单缓冲：tileLength 个 float16 元素（16KB/缓冲）
        uint32_t bufferSize = static_cast<uint32_t>(tileLength) * sizeof(half);
        pipe_.InitBuffer(xLocal_, 1, bufferSize);
        pipe_.InitBuffer(yLocal_, 1, bufferSize);
        pipe_.InitBuffer(zLocal_, 1, bufferSize);
    }

    /**
     * @brief 主计算流程：本核区间内按 tileLength 分块执行 CopyIn -> Add -> CopyOut
     */
    __aicore__ inline void Process()
    {
        if (coreLength_ <= 0) {
            return;
        }
        int32_t offset = 0;
        while (offset < coreLength_) {
            int32_t remain = coreLength_ - offset;
            int32_t count = (remain < tileLength_) ? remain : tileLength_;
            CopyIn(xGm_, xLocal_, count);
            CopyIn(yGm_, yLocal_, count);
            AscendC::Add(zLocal_, xLocal_, yLocal_, count);
            CopyOut(zLocal_, zGm_, count);
            xGm_ += count;
            yGm_ += count;
            zGm_ += count;
            offset += count;
        }
    }

private:
    TPipe pipe_;
    TQue<QuePos::AQ, 1> xLocal_{pipe_};
    TQue<QuePos::BQ, 1> yLocal_{pipe_};
    TQue<QuePos::CC, 1> zLocal_{pipe_};
    GlobalBuffer<__gm__ half> xGm_;
    GlobalBuffer<__gm__ half> yGm_;
    GlobalBuffer<__gm__ half> zGm_;
    int32_t coreLength_ = 0;   // 本核处理元素总数
    int32_t startIdx_ = 0;     // 本核处理区间起始下标
    int32_t tileLength_ = 0;   // 单次搬运/计算元素数
};

/**
 * @brief 算子入口函数
 *
 * 参数顺序固定为：输入、输出、workspace、tiling，不可调整。
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    TilingData tilingData;
    GetTiling().CopyIn(tilingData, sizeof(TilingData));
    const optiling::AddCustomTilingData *addTiling =
        tilingData.GetTilingData<optiling::AddCustomTilingData>();
    if (addTiling == nullptr) {
        return;
    }
    AddCustomOp op;
    op.Init(x, y, z, addTiling->baseLength, addTiling->extraNum, addTiling->tileLength);
    op.Process();
}

/**
 * gcd123.cpp — Gcd123 算子 Kernel 侧实现（AscendC）
 *
 * 功能：对两个 float16 输入 self、other 按位求最大公约数（GCD），
 *       支持 4 维 [N4, N3, N2, N1] 的 Broadcast，结果写入 out。
 * 实现：float16 中的值按整数值参与运算：
 *       1. 逐元素 gather 读取两输入（广播维步幅为 0，天然完成广播）；
 *       2. 转 int32 取绝对值后，用带边界的向量化欧几里得算法求 GCD；
 *          迭代形式（mask = (b != 0)，active 时执行一步辗转相除，
 *          inactive 时保持 a 不变，从而无需数据相关的 break）：
 *            denom = active ? b : 1     （避免除零）
 *            r     = active ? (a % denom) : a
 *            a     = active ? b : a
 *            b     = active ? r : 0
 *       3. 结果转回 float16，连续写回 GM。
 */
#include "kernel_operator.h"
#include "gcd123_tiling.h"

using namespace AscendC;

// 核内一次向量处理的元素数，需与 op_host/gcd123_tiling.cpp 保持一致
constexpr uint32_t TILE_LENGTH = 128;
// int32 范围内欧几里得算法的迭代上界（最坏情形约 31 步）
constexpr int32_t MAX_GCD_ITER = 32;

class Gcd123Kernel {
public:
    __aicore__ inline Gcd123Kernel() {}

    __aicore__ inline void Init(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                const optiling::Gcd123TilingData &tiling)
    {
        selfGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(self));
        otherGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(other));
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(out));

        totalLength_ = tiling.totalLength;
        for (uint32_t i = 0; i < optiling::GCD123_DIM_NUM; ++i) {
            outShape_[i] = tiling.outShape[i];
            selfStride_[i] = tiling.selfStride[i];
            otherStride_[i] = tiling.otherStride[i];
        }

        // 按核划分连续的处理区间 [startIndex_, endIndex_)
        uint32_t blockIdx = GetBlockIdx();
        uint32_t blockNum = GetBlockNum();
        uint32_t perBlock = (totalLength_ + blockNum - 1) / blockNum;
        startIndex_ = blockIdx * perBlock;
        uint32_t end = startIndex_ + perBlock;
        endIndex_ = (end < totalLength_) ? end : totalLength_;
    }

    __aicore__ inline void Process()
    {
        AllocateBuffer();
        uint32_t tileNum = (endIndex_ - startIndex_ + TILE_LENGTH - 1) / TILE_LENGTH;
        for (uint32_t t = 0; t < tileNum; ++t) {
            uint32_t start = startIndex_ + t * TILE_LENGTH;
            uint32_t cnt = Min(TILE_LENGTH, endIndex_ - start);
            GatherIn(start, cnt);
            ComputeGcd(cnt);
            CopyOut(start, cnt);
        }
    }

    __aicore__ inline ~Gcd123Kernel() {}

private:
    __aicore__ inline uint32_t Min(uint32_t a, uint32_t b) const
    {
        return (a < b) ? a : b;
    }

    __aicore__ inline void AllocateBuffer()
    {
        pipe_.InitBuffer(selfFp16Buf_, TILE_LENGTH * sizeof(half));
        pipe_.InitBuffer(otherFp16Buf_, TILE_LENGTH * sizeof(half));
        pipe_.InitBuffer(outFp16Buf_, TILE_LENGTH * sizeof(half));
        pipe_.InitBuffer(aBuf_, TILE_LENGTH * sizeof(int32_t));
        pipe_.InitBuffer(bBuf_, TILE_LENGTH * sizeof(int32_t));
        pipe_.InitBuffer(rBuf_, TILE_LENGTH * sizeof(int32_t));
        pipe_.InitBuffer(denomBuf_, TILE_LENGTH * sizeof(int32_t));
        pipe_.InitBuffer(maskBuf_, TILE_LENGTH * sizeof(uint8_t));

        selfFp16_ = selfFp16Buf_.Get<half>();
        otherFp16_ = otherFp16Buf_.Get<half>();
        outFp16_ = outFp16Buf_.Get<half>();
        aInt_ = aBuf_.Get<int32_t>();
        bInt_ = bBuf_.Get<int32_t>();
        rInt_ = rBuf_.Get<int32_t>();
        denomInt_ = denomBuf_.Get<int32_t>();
        mask_ = maskBuf_.Get<uint8_t>();
    }

    /**
     * 按 Broadcast 步幅逐元素 gather 两输入。
     * 广播维步幅为 0，等价于重复读取同一个源元素。
     */
    __aicore__ inline void GatherIn(uint32_t start, uint32_t cnt)
    {
        for (uint32_t j = 0; j < cnt; ++j) {
            uint32_t idx = start + j;
            uint32_t c1 = idx % outShape_[3];
            uint32_t t3 = idx / outShape_[3];
            uint32_t c2 = t3 % outShape_[2];
            uint32_t t2 = t3 / outShape_[2];
            uint32_t c3 = t2 % outShape_[1];
            uint32_t c4 = t2 / outShape_[1];

            uint32_t selfOffset =
                c4 * selfStride_[0] + c3 * selfStride_[1] + c2 * selfStride_[2] + c1 * selfStride_[3];
            uint32_t otherOffset =
                c4 * otherStride_[0] + c3 * otherStride_[1] + c2 * otherStride_[2] + c1 * otherStride_[3];

            DataCopy(selfFp16_[j], selfGm_[selfOffset], 1);
            DataCopy(otherFp16_[j], otherGm_[otherOffset], 1);
        }
    }

    /**
     * 向量化欧几里得算法：float16 -> int32 取模迭代 -> float16。
     * 迭代上界 MAX_GCD_ITER 覆盖 int32 最坏输入（斐波那契最坏约 31 步）。
     */
    __aicore__ inline void ComputeGcd(uint32_t cnt)
    {
        // 0 / 1 常量向量，用于 Select
        pipe_.InitBuffer(zeroBuf_, TILE_LENGTH * sizeof(int32_t));
        pipe_.InitBuffer(oneBuf_, TILE_LENGTH * sizeof(int32_t));
        LocalTensor<int32_t> zeroInt = zeroBuf_.Get<int32_t>();
        LocalTensor<int32_t> oneInt = oneBuf_.Get<int32_t>();
        Duplicate(zeroInt, 0, cnt);
        Duplicate(oneInt, 1, cnt);

        // float16 -> int32 并取绝对值（GCD 按整数值定义）
        Cast(aInt_, selfFp16_, RoundMode::CAST_FLOOR, cnt);
        Cast(bInt_, otherFp16_, RoundMode::CAST_FLOOR, cnt);
        Abs(aInt_, aInt_, cnt);
        Abs(bInt_, bInt_, cnt);

        for (int32_t i = 0; i < MAX_GCD_ITER; ++i) {
            // mask = (b != 0)：b 为 0 之后 a 保持不变（即最终 GCD）
            Compare(mask_, bInt_, zeroInt, CMPMODE::NE, cnt);

            // denom = active ? b : 1，避免 b == 0 时取模除零
            Select(denomInt_, mask_, bInt_, oneInt, SELMODE::VSEL_TENSOR_TENSOR_MODE, cnt);
            // r = active ? (a % denom) : a
            Mod(rInt_, aInt_, denomInt_, cnt);
            Select(rInt_, mask_, rInt_, aInt_, SELMODE::VSEL_TENSOR_TENSOR_MODE, cnt);
            // a = active ? b : a ; b = active ? r : 0
            Select(aInt_, mask_, bInt_, aInt_, SELMODE::VSEL_TENSOR_TENSOR_MODE, cnt);
            Select(bInt_, mask_, rInt_, zeroInt, SELMODE::VSEL_TENSOR_TENSOR_MODE, cnt);
        }
    }

    __aicore__ inline void CopyOut(uint32_t start, uint32_t cnt)
    {
        // GCD 结果为非负整数，转回 float16 精确无损
        Cast(outFp16_, aInt_, RoundMode::CAST_NONE, cnt);
        DataCopy(outGm_[start], outFp16_, cnt);
    }

private:
    TPipe pipe_;
    GlobalTensor<half> selfGm_;
    GlobalTensor<half> otherGm_;
    GlobalTensor<half> outGm_;

    TBuf<TPosition::VECCAL0> selfFp16Buf_;
    TBuf<TPosition::VECCAL0> otherFp16Buf_;
    TBuf<TPosition::VECCAL0> outFp16Buf_;
    TBuf<TPosition::VECCAL0> aBuf_;
    TBuf<TPosition::VECCAL0> bBuf_;
    TBuf<TPosition::VECCAL0> rBuf_;
    TBuf<TPosition::VECCAL0> denomBuf_;
    TBuf<TPosition::VECCAL0> maskBuf_;
    TBuf<TPosition::VECCAL0> zeroBuf_;
    TBuf<TPosition::VECCAL0> oneBuf_;

    LocalTensor<half> selfFp16_;
    LocalTensor<half> otherFp16_;
    LocalTensor<half> outFp16_;
    LocalTensor<int32_t> aInt_;
    LocalTensor<int32_t> bInt_;
    LocalTensor<int32_t> rInt_;
    LocalTensor<int32_t> denomInt_;
    LocalTensor<uint8_t> mask_;

    uint32_t totalLength_ = 0;
    uint32_t outShape_[optiling::GCD123_DIM_NUM] = {0};
    uint32_t selfStride_[optiling::GCD123_DIM_NUM] = {0};
    uint32_t otherStride_[optiling::GCD123_DIM_NUM] = {0};
    uint32_t startIndex_ = 0;
    uint32_t endIndex_ = 0;
};

extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    Gcd123Kernel kernel;
    kernel.Init(self, other, out, tilingData);
    kernel.Process();
}

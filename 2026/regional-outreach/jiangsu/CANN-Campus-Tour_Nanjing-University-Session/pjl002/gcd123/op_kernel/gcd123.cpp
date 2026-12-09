/**
 * gcd123 算子核函数（AscendC）
 *
 * 功能：逐元素求最大公约数，out[i] = gcd(|self|, |other|)
 *
 * 语义（float16 输入/输出）：
 *   1. 取绝对值；
 *   2. 向零截断取整（float16 最大有限值为 65504，截断到 int32 必然无损、无溢出）；
 *   3. 欧几里得算法求最大公约数：gcd(0, 0) = 0，gcd(0, x) = |x|，结果非负；
 *   4. 结果写回 float16。
 *
 * 广播：self / other 满足 numpy 风格广播（右侧对齐，维长 1 或缺失可广播），
 *   输出 Shape 为广播结果。核内将每个输出元素的线性下标分解为 4 维坐标，
 *   再按 coord % shape_k 映射回 self / other 的下标（shape_k == 1 时映射为 0）。
 *
 * 多核：输出数据按连续区间切分到各 AI Core（blockDim 由 Host 侧 SetBlockDim 指定）。
 *
 * 实现说明：逐元素标量循环为功能实现，正确性覆盖任意广播组合；
 *   若需高性能版本，可在 self / other Shape 与输出一致（无广播）时增加
 *   向量化快路径（LocalTensor 分块 + 向量指令）。
 */
#include "kernel_operator.h"

#include "gcd123_tiling.h"

using namespace AscendC;

namespace {
constexpr int64_t MAX_DIM = 4;
} // namespace

class KernelGcd123 {
public:
    __aicore__ inline KernelGcd123() {}

    /**
     * 初始化：记录 Shape / 步长，计算当前核的输出区间，绑定 GM 地址
     */
    __aicore__ inline void Init(GM_ADDR selfAddr, GM_ADDR otherAddr, GM_ADDR outAddr,
                                const Gcd123TilingData &tiling)
    {
        this->outTotal_ = tiling.outTotal;

        for (int64_t k = 0; k < MAX_DIM; ++k) {
            outShape_[k] = tiling.outShape[k];
            selfShape_[k] = tiling.selfShape[k];
            otherShape_[k] = tiling.otherShape[k];
        }

        // 行主序步长：最内维步长为 1
        outStride_[MAX_DIM - 1] = 1;
        selfStride_[MAX_DIM - 1] = 1;
        otherStride_[MAX_DIM - 1] = 1;
        for (int64_t k = MAX_DIM - 2; k >= 0; --k) {
            outStride_[k] = outStride_[k + 1] * outShape_[k + 1];
            selfStride_[k] = selfStride_[k + 1] * selfShape_[k + 1];
            otherStride_[k] = otherStride_[k + 1] * otherShape_[k + 1];
        }

        // 多核切分：当前核负责输出连续区间 [start_, start_ + coreTotal_)
        const uint32_t blockNum = GetBlockNum();
        const uint32_t blockIdx = GetBlockIdx();
        const int64_t perCore = (this->outTotal_ + blockNum - 1) / blockNum;
        this->start_ = static_cast<int64_t>(blockIdx) * perCore;
        const int64_t remain = this->outTotal_ - this->start_;
        this->coreTotal_ = (remain > perCore) ? perCore : ((remain > 0) ? remain : 0);

        // 绑定输入 / 输出 GM 地址
        selfGm_.SetGlobalBuffer((__gm__ __fp16 *)selfAddr,
                                static_cast<uint32_t>(ShapeProduct(selfShape_)));
        otherGm_.SetGlobalBuffer((__gm__ __fp16 *)otherAddr,
                                 static_cast<uint32_t>(ShapeProduct(otherShape_)));
        outGm_.SetGlobalBuffer((__gm__ __fp16 *)outAddr, static_cast<uint32_t>(this->outTotal_));
    }

    /**
     * 核心处理：逐元素完成 广播索引映射 + GCD 计算
     */
    __aicore__ inline void Process()
    {
        for (int64_t i = 0; i < coreTotal_; ++i) {
            const int64_t gi = start_ + i;

            // 输出线性下标 -> 4 维坐标 (c0, c1, c2, c3)
            const int64_t c0 = gi / outStride_[0];
            const int64_t r1 = gi % outStride_[0];
            const int64_t c1 = r1 / outStride_[1];
            const int64_t r2 = r1 % outStride_[1];
            const int64_t c2 = r2 / outStride_[2];
            const int64_t c3 = r2 % outStride_[2];

            // 广播映射：coord % shape_k（广播维 shape_k == 1 时映射为 0）
            const int64_t si = (c0 % selfShape_[0]) * selfStride_[0]
                             + (c1 % selfShape_[1]) * selfStride_[1]
                             + (c2 % selfShape_[2]) * selfStride_[2]
                             + (c3 % selfShape_[3]) * selfStride_[3];
            const int64_t oi = (c0 % otherShape_[0]) * otherStride_[0]
                             + (c1 % otherShape_[1]) * otherStride_[1]
                             + (c2 % otherShape_[2]) * otherStride_[2]
                             + (c3 % otherShape_[3]) * otherStride_[3];

            const int32_t a = ToAbsInt32(selfGm_[static_cast<uint32_t>(si)]);
            const int32_t b = ToAbsInt32(otherGm_[static_cast<uint32_t>(oi)]);
            const int32_t g = EuclidGcd(a, b);
            outGm_[static_cast<uint32_t>(gi)] = static_cast<__fp16>(static_cast<float>(g));
        }
    }

private:
    // Shape 元素总数
    __aicore__ inline int64_t ShapeProduct(const int64_t shape[MAX_DIM])
    {
        int64_t p = 1;
        for (int64_t k = 0; k < MAX_DIM; ++k) {
            p *= shape[k];
        }
        return p;
    }

    // float16 -> 绝对值 -> 向零截断 int32（fp16 有限值最大 65504，保证不溢出）
    __aicore__ inline int32_t ToAbsInt32(__fp16 v)
    {
        int32_t x = static_cast<int32_t>(static_cast<float>(v));
        return (x < 0) ? -x : x;
    }

    // 欧几里得算法（a, b >= 0）：gcd(0, 0) = 0
    __aicore__ inline int32_t EuclidGcd(int32_t a, int32_t b)
    {
        while (b != 0) {
            const int32_t t = a % b;
            a = b;
            b = t;
        }
        return a;
    }

    int64_t outShape_[MAX_DIM];
    int64_t selfShape_[MAX_DIM];
    int64_t otherShape_[MAX_DIM];
    int64_t outStride_[MAX_DIM];
    int64_t selfStride_[MAX_DIM];
    int64_t otherStride_[MAX_DIM];
    int64_t outTotal_;
    int64_t start_;
    int64_t coreTotal_;
    GlobalTensor<__fp16> selfGm_;
    GlobalTensor<__fp16> otherGm_;
    GlobalTensor<__fp16> outGm_;
};

extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                             GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);
    KernelGcd123 op;
    op.Init(self, other, out, tilingData);
    op.Process();
}

/**
 * gcd123 核函数（Device 侧）：逐元素求最大公约数（GCD），支持 Broadcast。
 *
 * 计算流程：
 *   1. 每个 AI Core 负责输出元素的一段连续区间
 *      [blockIdx * coreSize, min((blockIdx + 1) * coreSize, outSize))；
 *   2. 对每个输出线性索引，先分解为 4 维坐标，再按 broadcast 步长映射到
 *      self / other 的输入线性索引（broadcast 维 shape=1，对应步长置 0）；
 *   3. float16 → int32（向零截断），按绝对值做欧几里得算法求 GCD，
 *      结果转回 float16 写出。
 *
 * 说明：本实现采用逐元素标量 GM 访问（正确性优先），
 *      大 tensor 场景可用虚拟 shape tiling + UB 流水线做性能优化。
 */
#include "kernel_operator.h"

#include "gcd123_tiling.h"

namespace {
constexpr int64_t DIM_NUM = 4;

// 欧几里得算法 GCD：按绝对值计算，gcd(0, 0) = 0
__aicore__ inline int32_t GcdInt(int32_t a, int32_t b)
{
    a = a < 0 ? -a : a;
    b = b < 0 ? -b : b;
    while (b != 0) {
        int32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

class Gcd123Kernel {
public:
    __aicore__ inline void Init(const __gm__ __half *self, const __gm__ __half *other, __gm__ __half *out,
                                const Gcd123TilingData &tilingData)
    {
        for (int64_t i = 0; i < DIM_NUM; ++i) {
            selfShape_[i] = tilingData.selfShape[i];
            otherShape_[i] = tilingData.otherShape[i];
            outShape_[i] = tilingData.outShape[i];
        }
        outSize_ = tilingData.outSize;
        coreSize_ = tilingData.coreSize;
        self_ = self;
        other_ = other;
        out_ = out;

        // 计算行步长（最内维连续，步长 1）；
        // self / other 按各自 shape 计算步长，broadcast 维（shape=1）步长置 0，
        // 使该维坐标变化时仍读取同一输入元素
        for (int64_t i = DIM_NUM - 1; i >= 0; --i) {
            selfStride_[i] = (i == DIM_NUM - 1) ? 1 : selfStride_[i + 1] * selfShape_[i + 1];
            otherStride_[i] = (i == DIM_NUM - 1) ? 1 : otherStride_[i + 1] * otherShape_[i + 1];
        }
        for (int64_t i = 0; i < DIM_NUM; ++i) {
            if (selfShape_[i] == 1) {
                selfStride_[i] = 0;
            }
            if (otherShape_[i] == 1) {
                otherStride_[i] = 0;
            }
        }
    }

    __aicore__ inline void Process()
    {
        int64_t begin = static_cast<int64_t>(AscendC::GetBlockIdx()) * coreSize_;
        int64_t end = begin + coreSize_;
        if (end > outSize_) {
            end = outSize_;
        }

        for (int64_t idx = begin; idx < end; ++idx) {
            // 将输出线性索引分解为 4 维坐标 (n0, n1, n2, n3)
            int64_t n3 = idx % outShape_[3];
            int64_t r = idx / outShape_[3];
            int64_t n2 = r % outShape_[2];
            r = r / outShape_[2];
            int64_t n1 = r % outShape_[1];
            int64_t n0 = r / outShape_[1];

            // 按 broadcast 步长映射到 self / other 的线性索引
            int64_t selfIdx =
                n0 * selfStride_[0] + n1 * selfStride_[1] + n2 * selfStride_[2] + n3 * selfStride_[3];
            int64_t otherIdx =
                n0 * otherStride_[0] + n1 * otherStride_[1] + n2 * otherStride_[2] + n3 * otherStride_[3];

            int32_t a = static_cast<int32_t>(self_[selfIdx]);  // float16 → int32，向零截断
            int32_t b = static_cast<int32_t>(other_[otherIdx]);
            out_[idx] = static_cast<__half>(GcdInt(a, b));
        }
    }

private:
    int64_t selfShape_[DIM_NUM];
    int64_t otherShape_[DIM_NUM];
    int64_t outShape_[DIM_NUM];
    int64_t selfStride_[DIM_NUM];
    int64_t otherStride_[DIM_NUM];
    int64_t outSize_;
    int64_t coreSize_;
    const __gm__ __half *self_;
    const __gm__ __half *other_;
    __gm__ __half *out_;
};
}  // namespace

extern "C" __global__ __aicore__ void gcd123(__gm__ uint8_t *self, __gm__ uint8_t *other, __gm__ uint8_t *out,
                                             __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
    AscendC::InitSocState();

    REGISTER_TILING_DEFAULT(Gcd123TilingData);  // 注册TilingData结构体类型
    GET_TILING_DATA(tilingData, tiling);        // 反序列化tiling参数为结构体实例

    Gcd123Kernel op;
    op.Init(reinterpret_cast<const __gm__ __half *>(self), reinterpret_cast<const __gm__ __half *>(other),
            reinterpret_cast<__gm__ __half *>(out), tilingData);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}

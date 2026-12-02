/**
 * Gcd123 算子 Kernel 侧（AscendC）实现
 *
 * 功能：逐元素求最大公约数  out = GCD(self, other)
 *  - self 与 other 满足 Broadcast 关系（4 维）
 *  - out shape = Broadcast(self, other)
 *  - dtype 为 float16，数据格式 ND
 *
 * GCD 语义（float16 存储、整数计算）：
 *  1. 输入 float16 转 int32（四舍五入；±inf / NaN 按 0 处理）
 *  2. 取绝对值后按欧几里得算法求整数最大公约数
 *  3. 结果转回 float16 写出
 *  特例：GCD(0, x) = x，GCD(0, 0) = 0
 *
 * 调度方式：输出元素总数按核均分（blockDim），每个核负责一段连续的
 * 输出线性索引区间；对区间内每个输出元素做 Broadcast 坐标映射后计算。
 */
#include "kernel_operator.h"

#include "gcd123_tiling.h"

namespace {

// float16 转 int32（四舍五入）；NaN / ±inf / 超 int32 范围一律按 0 处理
__aicore__ inline int32_t HalfToInt32(half v)
{
    float f = static_cast<float>(v);
    if (f != f) { // NaN
        return 0;
    }
    if (f > 1e9f || f < -1e9f) { // ±inf 或超出 int32 安全范围
        return 0;
    }
    if (f >= 0.0f) {
        return static_cast<int32_t>(f + 0.5f);
    }
    return static_cast<int32_t>(f - 0.5f);
}

// 整数最大公约数（欧几里得算法），负数取绝对值
__aicore__ inline int32_t GcdInt32(int32_t a, int32_t b)
{
    if (a < 0) {
        a = -a;
    }
    if (b < 0) {
        b = -b;
    }
    while (b != 0) {
        int32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

} // namespace

class KernelGcd123 {
public:
    __aicore__ inline KernelGcd123() {}

    __aicore__ inline void Init(__gm__ half *self, __gm__ half *other, __gm__ half *out,
                                const Gcd123TilingData *tiling)
    {
        selfGm_ = self;
        otherGm_ = other;
        outGm_ = out;
        totalNum_ = tiling->totalNum;
        blockDim_ = tiling->blockDim;
        for (uint32_t d = 0; d < GCD123_SHAPE_DIM; d++) {
            selfShape_[d] = tiling->selfShape[d];
            otherShape_[d] = tiling->otherShape[d];
            outShape_[d] = tiling->outShape[d];
        }
    }

    __aicore__ inline void Process()
    {
        if (totalNum_ == 0) {
            return;
        }

        // 本核负责的输出线性索引区间 [start, end)
        uint32_t blockIdx = AscendC::GetBlockIdx();
        uint32_t start = blockIdx * blockDim_;
        if (start >= totalNum_) {
            return; // 数据量较小时，本核未分到数据
        }
        uint32_t end = start + blockDim_;
        if (end > totalNum_) {
            end = totalNum_;
        }

        for (uint32_t lo = start; lo < end; lo++) {
            // 1) 输出线性索引 lo 展开为 4 维坐标 (i4, i3, i2, i1)
            uint32_t r = lo;
            uint32_t i1 = r % outShape_[3];
            r = r / outShape_[3];
            uint32_t i2 = r % outShape_[2];
            r = r / outShape_[2];
            uint32_t i3 = r % outShape_[1];
            uint32_t i4 = r / outShape_[1];

            // 2) Broadcast 映射：输入坐标 = 输出坐标 % 输入对应维大小
            uint32_t s4 = i4 % selfShape_[0];
            uint32_t s3 = i3 % selfShape_[1];
            uint32_t s2 = i2 % selfShape_[2];
            uint32_t s1 = i1 % selfShape_[3];
            uint32_t o4 = i4 % otherShape_[0];
            uint32_t o3 = i3 % otherShape_[1];
            uint32_t o2 = i2 % otherShape_[2];
            uint32_t o1 = i1 % otherShape_[3];

            // 3) 计算两个输入的 4 维坐标对应的线性偏移
            uint32_t selfOff = ((s4 * selfShape_[1] + s3) * selfShape_[2] + s2) * selfShape_[3] + s1;
            uint32_t otherOff = ((o4 * otherShape_[1] + o3) * otherShape_[2] + o2) * otherShape_[3] + o1;

            // 4) 计算 GCD 并写出
            half sv = selfGm_[selfOff];
            half ov = otherGm_[otherOff];
            int32_t g = GcdInt32(HalfToInt32(sv), HalfToInt32(ov));
            outGm_[lo] = static_cast<half>(static_cast<float>(g));
        }
    }

private:
    __gm__ half *selfGm_;
    __gm__ half *otherGm_;
    __gm__ half *outGm_;
    uint32_t totalNum_;
    uint32_t blockDim_;
    uint32_t selfShape_[GCD123_SHAPE_DIM];
    uint32_t otherShape_[GCD123_SHAPE_DIM];
    uint32_t outShape_[GCD123_SHAPE_DIM];
};

extern "C" __global__ __aicore__ void gcd123(__gm__ uint8_t *self, __gm__ uint8_t *other, __gm__ uint8_t *out,
                                             __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
    (void)workspace; // 本算子不使用 workspace
    AscendC::InitSocState();

    // 取出 Host 侧传入的 Tiling 数据
    REGISTER_TILING_DEFAULT(Gcd123TilingData);
    GET_TILING_DATA(tilingData, tiling);

    KernelGcd123 op;
    op.Init((__gm__ half *)self, (__gm__ half *)other, (__gm__ half *)out, &tilingData);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}

/**
 * Gcd123 算子 Kernel 侧实现（Ascend C）
 *
 * 功能：逐元素计算最大公约数（GCD）。
 * 语义约定：
 *   1. 输入 self/other 为 float16，先按向零截断转为 int32；
 *   2. 取绝对值后用欧几里得辗转相除法求 GCD，约定 gcd(0, 0) = 0；
 *   3. 结果转回 float16 写入输出 out。
 *
 * 数据布局：ND。两个输入 shape 的 Broadcast 关系由 Host 侧 InferShape 推导，
 *           输出 out 的 shape 为广播后的 shape；Kernel 按输出元素顺序线性计算。
 * 多核策略：数据按核均分（余数分配给前几个核），每个核内按 tileLength 个元素
 *           分 tile 处理：GM -> UB(DataCopy) -> 标量计算 -> UB -> GM。
 */
#include <cstdint>

#include "kernel_operator.h"
#include "gcd123_tiling.h"

using namespace AscendC;

namespace {

constexpr uint32_t BUFFER_NUM = 2;  // 每个 queue 的 UB buffer 个数（双缓冲）

// float 按向零截断转 int32；越界/NaN/Inf 一律按 0 处理，保证 Kernel 行为确定
__aicore__ inline int32_t FloatToGcdInt32(float value)
{
    if (value < -2147483648.0f || value > 2147483647.0f) {
        return 0;
    }
    return static_cast<int32_t>(value);
}

// 取绝对值（用无符号运算实现，避免 INT32_MIN 取负的未定义行为）
__aicore__ inline uint32_t AbsAsUint32(int32_t value)
{
    return (value < 0) ? (static_cast<uint32_t>(0) - static_cast<uint32_t>(value))
                       : static_cast<uint32_t>(value);
}

// 欧几里得辗转相除法：GCD(|a|, |b|)，gcd(0, 0) = 0
__aicore__ inline uint32_t EuclidGcd(int32_t a, int32_t b)
{
    uint32_t ua = AbsAsUint32(a);
    uint32_t ub = AbsAsUint32(b);
    while (ub != 0) {
        const uint32_t r = ua % ub;
        ua = ub;
        ub = r;
    }
    return ua;
}

}  // namespace

class KernelGcd123 {
public:
    __aicore__ inline KernelGcd123() {}

    __aicore__ inline void Init(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                const Gcd123TilingData &tilingData)
    {
        this->tilingData = tilingData;
        const uint32_t blockIdx = GetBlockIdx();
        // 本核负责的元素数：基础长度 + 前 blockRemainder 个核各 +1
        this->blockLength = tilingData.blockBaseLen + ((blockIdx < tilingData.blockRemainder) ? 1 : 0);
        this->tileNum = (this->blockLength + tilingData.tileLength - 1) / tilingData.tileLength;

        selfGlobal.SetGlobalBuffer((__gm__ DTYPE_SELF *)self);
        otherGlobal.SetGlobalBuffer((__gm__ DTYPE_OTHER *)other);
        outGlobal.SetGlobalBuffer((__gm__ DTYPE_OUT *)out);

        const uint32_t tileBytes = tilingData.tileLength * sizeof(DTYPE_SELF);
        pipe.InitBuffer(selfQueue, BUFFER_NUM, tileBytes);
        pipe.InitBuffer(otherQueue, BUFFER_NUM, tileBytes);
        pipe.InitBuffer(outQueue, BUFFER_NUM, tileBytes);
    }

    __aicore__ inline void Process()
    {
        for (uint32_t i = 0; i < tileNum; ++i) {
            const uint32_t offset = i * tilingData.tileLength;
            const uint32_t length =
                (offset + tilingData.tileLength <= blockLength) ? tilingData.tileLength
                                                                : (blockLength - offset);
            CopyIn(offset, length);
            Compute(length);
            CopyOut(offset, length);
        }
    }

private:
    // GM -> UB：只搬运本 tile 的有效元素数 length，避免最后一块越界读
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t length)
    {
        LocalTensor<DTYPE_SELF> selfLocal = selfQueue.AllocTensor<DTYPE_SELF>();
        LocalTensor<DTYPE_OTHER> otherLocal = otherQueue.AllocTensor<DTYPE_OTHER>();
        DataCopy(selfLocal, selfGlobal[offset], length);
        DataCopy(otherLocal, otherGlobal[offset], length);
        selfQueue.EnQue(selfLocal);
        otherQueue.EnQue(otherLocal);
    }

    // 标量计算：float16 -> int32(截断) -> 欧几里得 GCD -> float16
    __aicore__ inline void Compute(uint32_t length)
    {
        LocalTensor<DTYPE_SELF> selfLocal = selfQueue.DeQue<DTYPE_SELF>();
        LocalTensor<DTYPE_OTHER> otherLocal = otherQueue.DeQue<DTYPE_OTHER>();
        LocalTensor<DTYPE_OUT> outLocal = outQueue.AllocTensor<DTYPE_OUT>();

        for (uint32_t i = 0; i < length; ++i) {
            const int32_t a = FloatToGcdInt32(static_cast<float>(selfLocal[i]));
            const int32_t b = FloatToGcdInt32(static_cast<float>(otherLocal[i]));
            const uint32_t gcd = EuclidGcd(a, b);
            outLocal[i] = static_cast<DTYPE_OUT>(static_cast<float>(gcd));
        }

        outQueue.EnQue(outLocal);
        selfQueue.FreeTensor(selfLocal);
        otherQueue.FreeTensor(otherLocal);
    }

    // UB -> GM：写回本 tile 的有效元素数 length
    __aicore__ inline void CopyOut(uint32_t offset, uint32_t length)
    {
        LocalTensor<DTYPE_OUT> outLocal = outQueue.DeQue<DTYPE_OUT>();
        DataCopy(outGlobal[offset], outLocal, length);
        outQueue.FreeTensor(outLocal);
    }

    TPipe pipe;
    TQue<TPosition::VECIN, BUFFER_NUM> selfQueue;
    TQue<TPosition::VECIN, BUFFER_NUM> otherQueue;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueue;
    GlobalTensor<DTYPE_SELF> selfGlobal;
    GlobalTensor<DTYPE_OTHER> otherGlobal;
    GlobalTensor<DTYPE_OUT> outGlobal;
    Gcd123TilingData tilingData;
    uint32_t blockLength = 0;
    uint32_t tileNum = 0;
};

// 入口参数名必须与算子原型中的输入/输出名一致：self、other、out，
// 框架自动追加 workspace 与 tiling 两个参数
extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                             GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(Gcd123TilingData);
    GET_TILING_DATA(tilingData, tiling);

    KernelGcd123 op;
    op.Init(self, other, out, tilingData);
    op.Process();
}

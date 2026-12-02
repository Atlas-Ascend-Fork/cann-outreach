/*
 * Function : 逐元素求最大公约数（GCD），支持 4 维 Broadcast
 *            out = gcd(self, other)
 *            self / other 形状 [N4, N3, N2, N1] 满足 NumPy 风格 Broadcast 关系，
 *            out 形状为 Broadcast 后的结果形状，数据类型 float16。
 *
 * 实现说明：
 *   - GCD 定义在整数上。float16 输入先截断取整（向零取整），再按 Euclid 算法
 *     求最大公约数，结果转回 float16 输出。
 *   - 负数按绝对值参与计算；gcd(0, 0) 定义为 0。
 *   - self / other / out 整体搬入 UB 后逐元素计算（标量循环 + Broadcast 索引
 *     映射），BLOCK_DIM 固定为 1（单 AIC 处理全部数据）。
 *   - UB 容量约束：2 * (selfTotal + otherTotal + outTotal) <= 192KB，
 *     由 Host 侧 TilingFunc 校验，Kernel 侧 ASSERT 兜底。
 */
#include "kernel_operator.h"
#include "gcd123_tiling.h"

using namespace AscendC;

#define DTYPE_X __half
#define DTYPE_Y __half
#define DTYPE_Z __half

constexpr uint32_t BUFFER_NUM = 1;    // 每级队列 tensor 个数（整体搬入，不分块）
constexpr uint32_t UB_ELEMS_PER_BUFFER = 32768; // 96KB / 2B（float16），单 buffer 上限

class KernelGcd123 {
public:
    __aicore__ inline KernelGcd123() {}

    __aicore__ inline void Init(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                const TilingData *tilingData)
    {
        ASSERT(tilingData != nullptr && "tilingData can not be null!");
        ASSERT(GetBlockNum() == 1 && "gcd123 requires block dim = 1!");

        this->selfTotal = tilingData->selfTotal;
        this->otherTotal = tilingData->otherTotal;
        this->outTotal = tilingData->outTotal;

        ASSERT(this->selfTotal <= UB_ELEMS_PER_BUFFER && "self total exceeds UB capacity!");
        ASSERT(this->otherTotal <= UB_ELEMS_PER_BUFFER && "other total exceeds UB capacity!");
        ASSERT(this->outTotal <= UB_ELEMS_PER_BUFFER && "out total exceeds UB capacity!");

        // 读取形状并计算行主序 stride：stride[3] = 1
        uint32_t s[4] = {tilingData->selfShape0, tilingData->selfShape1,
                         tilingData->selfShape2, tilingData->selfShape3};
        uint32_t o[4] = {tilingData->otherShape0, tilingData->otherShape1,
                         tilingData->otherShape2, tilingData->otherShape3};
        uint32_t d[4] = {tilingData->outShape0, tilingData->outShape1,
                         tilingData->outShape2, tilingData->outShape3};
        this->FillShapeStride(s, this->selfShape, this->selfStride);
        this->FillShapeStride(o, this->otherShape, this->otherStride);
        this->FillShapeStride(d, this->outShape, this->outStride);

        selfGm.SetGlobalBuffer((__gm__ DTYPE_X *)self, this->selfTotal);
        otherGm.SetGlobalBuffer((__gm__ DTYPE_Y *)other, this->otherTotal);
        outGm.SetGlobalBuffer((__gm__ DTYPE_Z *)out, this->outTotal);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->selfTotal * sizeof(DTYPE_X));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, this->otherTotal * sizeof(DTYPE_Y));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->outTotal * sizeof(DTYPE_Z));
    }

    __aicore__ inline void Process()
    {
        CopyIn();
        Compute();
        CopyOut();
    }

private:
    // 由形状填充 stride（行主序，shape[0] 为最外层）
    __aicore__ inline void FillShapeStride(const uint32_t shapeIn[4], uint32_t shape[4],
                                           uint32_t stride[4])
    {
        for (uint32_t i = 0; i < 4; ++i) {
            shape[i] = shapeIn[i];
        }
        stride[3] = 1;
        for (uint32_t i = 2; i >= 1; --i) {
            stride[i] = stride[i + 1] * shape[i + 1];
        }
        stride[0] = stride[1] * shape[1];
    }

    __aicore__ inline void CopyIn()
    {
        LocalTensor<DTYPE_X> xLocal = inQueueX.AllocTensor<DTYPE_X>();
        LocalTensor<DTYPE_Y> yLocal = inQueueY.AllocTensor<DTYPE_Y>();
        DataCopy(xLocal, selfGm[0], this->selfTotal);
        DataCopy(yLocal, otherGm[0], this->otherTotal);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute()
    {
        LocalTensor<DTYPE_X> xLocal = inQueueX.DeQue<DTYPE_X>();
        LocalTensor<DTYPE_Y> yLocal = inQueueY.DeQue<DTYPE_Y>();
        LocalTensor<DTYPE_Z> zLocal = outQueueZ.AllocTensor<DTYPE_Z>();

        // 4 维嵌套循环（行主序），逐元素做 Broadcast 索引映射 + GCD
        for (uint32_t d4 = 0; d4 < this->outShape[0]; ++d4) {
            for (uint32_t d3 = 0; d3 < this->outShape[1]; ++d3) {
                for (uint32_t d2 = 0; d2 < this->outShape[2]; ++d2) {
                    for (uint32_t d1 = 0; d1 < this->outShape[3]; ++d1) {
                        uint32_t xIdx = (d4 % this->selfShape[0]) * this->selfStride[0]
                                       + (d3 % this->selfShape[1]) * this->selfStride[1]
                                       + (d2 % this->selfShape[2]) * this->selfStride[2]
                                       + (d1 % this->selfShape[3]) * this->selfStride[3];
                        uint32_t yIdx = (d4 % this->otherShape[0]) * this->otherStride[0]
                                       + (d3 % this->otherShape[1]) * this->otherStride[1]
                                       + (d2 % this->otherShape[2]) * this->otherStride[2]
                                       + (d1 % this->otherShape[3]) * this->otherStride[3];
                        uint32_t zIdx = d4 * this->outStride[0]
                                       + d3 * this->outStride[1]
                                       + d2 * this->outStride[2]
                                       + d1 * this->outStride[3];

                        int32_t a = ToInt32(xLocal[xIdx]);
                        int32_t b = ToInt32(yLocal[yIdx]);
                        zLocal[zIdx] = ToHalf(Gcd(a, b));
                    }
                }
            }
        }

        outQueueZ.EnQue<DTYPE_Z>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut()
    {
        LocalTensor<DTYPE_Z> zLocal = outQueueZ.DeQue<DTYPE_Z>();
        DataCopy(outGm[0], zLocal, this->outTotal);
        outQueueZ.FreeTensor(zLocal);
    }

    // Euclid 算法求最大公约数（按绝对值计算；gcd(0,0) 定义为 0）
    __aicore__ inline int32_t Gcd(int32_t a, int32_t b)
    {
        if (a < 0) {
            a = -a;
        }
        if (b < 0) {
            b = -b;
        }
        while (b != 0) {
            int32_t r = a % b;
            a = b;
            b = r;
        }
        return a;
    }

    // float16 -> 整数（向零截断）
    __aicore__ inline int32_t ToInt32(DTYPE_X v)
    {
        return static_cast<int32_t>(static_cast<float>(v));
    }

    // 整数 -> float16
    __aicore__ inline DTYPE_Z ToHalf(int32_t v)
    {
        return static_cast<DTYPE_Z>(static_cast<float>(v));
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    GlobalTensor<DTYPE_X> selfGm;
    GlobalTensor<DTYPE_Y> otherGm;
    GlobalTensor<DTYPE_Z> outGm;

    uint32_t selfTotal;
    uint32_t otherTotal;
    uint32_t outTotal;
    uint32_t selfShape[4];
    uint32_t otherShape[4];
    uint32_t outShape[4];
    uint32_t selfStride[4];
    uint32_t otherStride[4];
    uint32_t outStride[4];
};

extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                             GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelGcd123 op;
    op.Init(self, other, out, &tilingData);
    if (TILING_KEY_IS(1)) {
        op.Process();
    }
}

#ifndef __CCE_KT_TEST__
// call of kernel function
void gcd123_do(uint32_t blockDim, void *l2ctrl, void *stream, uint8_t *self, uint8_t *other,
               uint8_t *out, uint8_t *workspace, uint8_t *tiling)
{
    gcd123<<<blockDim, l2ctrl, stream>>>(self, other, out, workspace, tiling);
}
#endif

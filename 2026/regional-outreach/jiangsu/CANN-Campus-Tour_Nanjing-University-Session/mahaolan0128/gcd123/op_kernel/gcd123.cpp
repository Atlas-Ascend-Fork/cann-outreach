/*
 * Gcd123 算子 Kernel 侧实现
 *
 * 功能: out = gcd(self, other)
 * 输入: self  (float16, ND, 4维 [N4,N3,N2,N1])
 *       other (float16, ND, 4维 [N4,N3,N2,N1])
 *       self 与 other 的 shape 满足 broadcast 关系
 * 输出: out   (float16, ND, shape 为 self 与 other broadcast 后的结果)
 *
 * 实现思路:
 *   1. GCD 是整数运算。float16 输入先截断转换为 int32，取绝对值后
 *      用辗转相除(欧几里得算法)求最大公约数，结果再转回 float16。
 *      (float16 可精确表示 [-65504, 65504] 范围内的整数，GCD 结果不超过 65504，
 *       因此 int -> float16 转换在值域内无损量化，仅受 float16 精度约束)
 *   2. broadcast 处理: 对输出张量的每个元素(4维坐标 i,j,k,l)，
 *      自/other 的取用坐标按对应维大小取模(该维大小为 1 时恒为 0)，
 *      即 selfIdx = (i%s4)*(s3*s2*s1) + (j%s3)*(s2*s1) + (k%s2)*s1 + (l%s1)。
 *   3. 输出元素在 GM 上连续排布: 每个 32 元素(1个向量)块内，
 *      用标量核逐元素算出 self/other 的 gather 下标，
 *      向量 GATHER 搬入 UB，标量核逐元素算 GCD，DataCopy 写回。
 *   4. 多核并行: 按 32 元素的块均分到各核(GetBlockIdx/GetBlockNum)。
 */

#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t VBLOCK = 32;  // 每次处理的向量块大小: 32 个元素(1 个向量)
constexpr int32_t RANK = 4;     // 4 维 shape

// 辗转相除求最大公约数(对输入取绝对值; gcd(0,0) 约定返回 0)
__aicore__ inline int32_t GcdInt32(int32_t a, int32_t b)
{
    a = (a < 0) ? -a : a;
    b = (b < 0) ? -b : b;
    while (b != 0) {
        int32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

class KernelGcd123 {
public:
    __aicore__ inline KernelGcd123() {}

    __aicore__ inline void Init(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                uint32_t selfDim0, uint32_t selfDim1, uint32_t selfDim2, uint32_t selfDim3,
                                uint32_t otherDim0, uint32_t otherDim1, uint32_t otherDim2, uint32_t otherDim3,
                                uint32_t outDim0, uint32_t outDim1, uint32_t outDim2, uint32_t outDim3,
                                uint32_t outTotal)
    {
        selfShape_[0] = selfDim0; selfShape_[1] = selfDim1;
        selfShape_[2] = selfDim2; selfShape_[3] = selfDim3;
        otherShape_[0] = otherDim0; otherShape_[1] = otherDim1;
        otherShape_[2] = otherDim2; otherShape_[3] = otherDim3;
        outShape_[0] = outDim0; outShape_[1] = outDim1;
        outShape_[2] = outDim2; outShape_[3] = outDim3;
        outTotal_ = outTotal;

        selfPtr_ = (const __gm__ half *)self;
        otherPtr_ = (const __gm__ half *)other;
        outPtr_ = (__gm__ half *)out;

        // 多核切分: 以 32 个元素为一个块, 尽量均分给各核
        totalBlocks_ = (outTotal_ + (uint32_t)VBLOCK - 1) / (uint32_t)VBLOCK;
        uint32_t coreNum = AscendC::GetBlockNum();
        uint32_t coreIdx = AscendC::GetBlockIdx();
        blocksPerCore_ = (totalBlocks_ + coreNum - 1) / coreNum;
        startBlock_ = coreIdx * blocksPerCore_;

        // 申请 UB
        pipe_.InitBuffer(selfIdxBuf_, VBLOCK);
        pipe_.InitBuffer(otherIdxBuf_, VBLOCK);
        pipe_.InitBuffer(selfDataBuf_, VBLOCK);
        pipe_.InitBuffer(otherDataBuf_, VBLOCK);
        pipe_.InitBuffer(outDataBuf_, VBLOCK);
    }

    __aicore__ inline void Process()
    {
        uint32_t endBlock = startBlock_ + blocksPerCore_;
        if (endBlock > totalBlocks_) {
            endBlock = totalBlocks_;
        }
        for (uint32_t block = startBlock_; block < endBlock; block++) {
            ProcessBlock(block * (uint32_t)VBLOCK);
        }
    }

private:
    // 处理输出张量中 [start, start+count) 段的 1 个向量块
    __aicore__ inline void ProcessBlock(uint32_t start)
    {
        uint32_t count = outTotal_ - start;
        if (count > (uint32_t)VBLOCK) {
            count = (uint32_t)VBLOCK;
        }

        LocalTensor<int32_t> selfIdx = selfIdxBuf_.Get<int32_t>();
        LocalTensor<int32_t> otherIdx = otherIdxBuf_.Get<int32_t>();
        LocalTensor<half> selfData = selfDataBuf_.Get<half>();
        LocalTensor<half> otherData = otherDataBuf_.Get<half>();
        LocalTensor<half> outData = outDataBuf_.Get<half>();

        // 1. 标量核: 逐元素计算 broadcast 下标
        //    输出 4 维坐标 (d0,d1,d2,d3) <- 线性下标 pos
        uint32_t o3 = outShape_[3];
        uint32_t o23 = outShape_[2] * outShape_[3];
        uint32_t o123 = outShape_[1] * o23;
        uint32_t s1 = selfShape_[3];
        uint32_t s21 = selfShape_[2] * selfShape_[3];
        uint32_t s321 = selfShape_[1] * s21;
        uint32_t t1 = otherShape_[3];
        uint32_t t21 = otherShape_[2] * otherShape_[3];
        uint32_t t321 = otherShape_[1] * t21;

        for (uint32_t i = 0; i < count; i++) {
            uint32_t pos = start + i;
            uint32_t d3 = pos % o3;
            uint32_t d2 = (pos / o3) % outShape_[2];
            uint32_t d1 = (pos / o23) % outShape_[1];
            uint32_t d0 = pos / o123;

            selfIdx[i] = (int32_t)((d0 % selfShape_[0]) * s321 +
                                    (d1 % selfShape_[1]) * s21 +
                                    (d2 % selfShape_[2]) * s1 +
                                    (d3 % s1));
            otherIdx[i] = (int32_t)((d0 % otherShape_[0]) * t321 +
                                     (d1 % otherShape_[1]) * t21 +
                                     (d2 % otherShape_[2]) * t1 +
                                     (d3 % t1));
        }
        // 尾块不足 32 时, 剩余下标补 0, 防止 GATHER 越界读
        for (uint32_t i = count; i < (uint32_t)VBLOCK; i++) {
            selfIdx[i] = 0;
            otherIdx[i] = 0;
        }

        // 2. 向量核: GATHER 取 broadcast 展开后的输入
        GATHER(selfData, selfPtr_, selfIdx, (int32_t)count);
        GATHER(otherData, otherPtr_, otherIdx, (int32_t)count);

        // 3. 标量核: 逐元素求 GCD
        //    half -> float -> int32(截断); 结果 int32 -> float16
        for (uint32_t i = 0; i < count; i++) {
            int32_t a = (int32_t)(float)selfData[i];
            int32_t b = (int32_t)(float)otherData[i];
            int32_t g = GcdInt32(a, b);
            outData[i] = (half)(uint16_t)g;
        }

        // 4. 结果在 GM 上连续, 直接 DataCopy 写回
        DataCopy(outPtr_ + start, outData, (int32_t)count);
    }

private:
    TPipe pipe_;
    TBuf<int32_t> selfIdxBuf_{pipe_};
    TBuf<int32_t> otherIdxBuf_{pipe_};
    TBuf<half> selfDataBuf_{pipe_};
    TBuf<half> otherDataBuf_{pipe_};
    TBuf<half> outDataBuf_{pipe_};

    const __gm__ half *selfPtr_;
    const __gm__ half *otherPtr_;
    __gm__ half *outPtr_;

    uint32_t selfShape_[RANK];
    uint32_t otherShape_[RANK];
    uint32_t outShape_[RANK];
    uint32_t outTotal_;
    uint32_t totalBlocks_;
    uint32_t startBlock_;
    uint32_t blocksPerCore_;
};

// 核函数入口: 参数顺序固定为 输入(self, other) -> 输出(out) -> workspace -> tiling
extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                             GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    KernelGcd123 op;
    op.Init(self, other, out,
            tiling_data.selfDim0, tiling_data.selfDim1, tiling_data.selfDim2, tiling_data.selfDim3,
            tiling_data.otherDim0, tiling_data.otherDim1, tiling_data.otherDim2, tiling_data.otherDim3,
            tiling_data.outDim0, tiling_data.outDim1, tiling_data.outDim2, tiling_data.outDim3,
            tiling_data.outTotal);
    op.Process();
}

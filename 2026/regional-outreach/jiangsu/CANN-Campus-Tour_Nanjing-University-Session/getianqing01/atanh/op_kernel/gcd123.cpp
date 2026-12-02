#include "kernel_operator.h"

#include "gcd123_tiling.h"

using namespace AscendC;

// gcd123 核函数实现：
// self 与 other 满足 Broadcast 关系，逐元素求最大公约数后写入 out。
// 数据类型为 float16（元素值按可被 fp16 精确表示的整数使用）。
// Kernel 采用逐元素标量路径：根据输出一维下标分解出 4 维坐标，
// 再按各输入自身步长定位输入元素，保证 dim==1 的维可正确广播。
class KernelGcd123 {
public:
    __aicore__ inline KernelGcd123() {}

    __aicore__ inline void Init(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                const Gcd123TilingData &tiling)
    {
        this->totalLength = tiling.totalLength;
        for (uint32_t i = 0; i < GCD123_SHAPE_DIM_NUM; i++) {
            this->selfDims[i] = tiling.selfDims[i];
            this->otherDims[i] = tiling.otherDims[i];
            this->outStrides[i] = tiling.outStrides[i];
            this->selfStrides[i] = tiling.selfStrides[i];
            this->otherStrides[i] = tiling.otherStrides[i];
        }

        selfGm.SetGlobalBuffer((__gm__ DTYPE_SELF *)self, totalLength);
        otherGm.SetGlobalBuffer((__gm__ DTYPE_OTHER *)other, totalLength);
        outGm.SetGlobalBuffer((__gm__ DTYPE_OUT *)out, totalLength);
    }

    __aicore__ inline void Process()
    {
        // 按 Block（AI Core）均分输出元素，最后一个 core 处理余量
        uint32_t blockIdx = GetBlockIdx();
        uint32_t blockNum = GetBlockNum();
        uint64_t perBlock = totalLength / blockNum;
        uint64_t start = perBlock * blockIdx;
        uint64_t end = (blockIdx == blockNum - 1) ? totalLength : start + perBlock;

        for (uint64_t i = start; i < end; i++) {
            float a = static_cast<float>(selfGm.GetValue(MapIndex(i, selfDims, selfStrides)));
            float b = static_cast<float>(otherGm.GetValue(MapIndex(i, otherDims, otherStrides)));
            outGm.SetValue(i, static_cast<DTYPE_OUT>(Gcd(a, b)));
        }
    }

private:
    // 将输出一维下标映射为指定输入的一维下标：
    // 先按输出步长分解出 4 维坐标，再对各输入按模维度方式广播（dim==1 时坐标为 0）
    __aicore__ inline uint64_t MapIndex(uint64_t flat, const uint32_t dims[GCD123_SHAPE_DIM_NUM],
                                        const uint64_t strides[GCD123_SHAPE_DIM_NUM])
    {
        uint64_t rem = flat;
        uint64_t index = 0;
        for (uint32_t k = 0; k < GCD123_SHAPE_DIM_NUM; k++) {
            uint64_t coord = rem / outStrides[k];
            rem -= coord * outStrides[k];
            // 广播维（dim==1）坐标恒取 0
            index += (coord % dims[k]) * strides[k];
        }
        return index;
    }

    // 基于欧几里得算法的标量 GCD；先取绝对值，gcd(a, 0) = a
    __aicore__ inline float Gcd(float a, float b)
    {
        a = a < 0 ? -a : a;
        b = b < 0 ? -b : b;
        while (b > 0) {
            // fmod(a, b)，元素为 fp16 可精确表示的整数，无需调用浮点库函数
            float t = a - static_cast<float>(static_cast<int64_t>(a / b)) * b;
            a = b;
            b = t;
        }
        return a;
    }

private:
    GlobalTensor<DTYPE_SELF> selfGm;
    GlobalTensor<DTYPE_OTHER> otherGm;
    GlobalTensor<DTYPE_OUT> outGm;
    uint64_t totalLength;
    uint32_t selfDims[GCD123_SHAPE_DIM_NUM];
    uint32_t otherDims[GCD123_SHAPE_DIM_NUM];
    uint64_t outStrides[GCD123_SHAPE_DIM_NUM];
    uint64_t selfStrides[GCD123_SHAPE_DIM_NUM];
    uint64_t otherStrides[GCD123_SHAPE_DIM_NUM];
};

// 核函数入口：参数顺序为 输入、输出、workspace、tiling
extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                             GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY); // 仅使用 Vector core

    REGISTER_TILING_DEFAULT(Gcd123TilingData); // 注册默认 TilingData 结构体
    GET_TILING_DATA(tilingData, tiling);       // 反序列化 Host 侧 Tiling 数据

    KernelGcd123 op;
    op.Init(self, other, out, tilingData);
    op.Process();
}

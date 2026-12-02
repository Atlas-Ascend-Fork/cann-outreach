/**
 * Gcd123 算子 Kernel 侧实现（AICore）
 *
 * 计算流程：
 *  1. 每个 AICore 按块处理 out 的线性索引区间（每块 blockSize 个元素）；
 *  2. 对每个 out 元素，通过广播索引映射得到 self / other 的对应线性索引；
 *  3. 将两个 float16 值整数化（负数取绝对值），用欧几里得算法求 GCD；
 *  4. 结果以 float16 写回 out。
 *
 * 设计说明：
 *  - GCD 是标量迭代算法（取模），且 Broadcast 使输入索引不保证连续，
 *    故本 kernel 采用标量 GM 访问（与 tiling 数据访问同一机制）保证正确性；
 *    如需高性能版本，可改为 DataCopy 向量加载，按最内维连续段优化，
 *    或采用"先展开 Broadcast、再逐元素计算"的两阶段方案。
 */
#ifndef GCD123_KERNEL_H
#define GCD123_KERNEL_H

#include <cstdint>

#include "kernel_operator.h"
#include "gcd123_tiling.h"

using namespace AscendC;

template <typename T>
class Gcd123Kernel {
public:
    __aicore__ inline Gcd123Kernel() {}

    /**
     * @brief 初始化 GM 指针与 tiling 数据
     * @param self   self 的 GM 地址（float16）
     * @param other  other 的 GM 地址（float16）
     * @param out    out 的 GM 地址（float16）
     * @param tiling Host 侧 tiling 数据的 GM 地址
     */
    __aicore__ inline void Init(GM_ADDR self, GM_ADDR other, GM_ADDR out, GM_ADDR tiling) {
        tilingData_ = reinterpret_cast<Gcd123TilingData *>(tiling);
        selfGm_ = reinterpret_cast<__gm__ T *>(self);
        otherGm_ = reinterpret_cast<__gm__ T *>(other);
        outGm_ = reinterpret_cast<__gm__ T *>(out);
    }

    /**
     * @brief 主计算流程：AICore 分块处理 out 的线性索引区间
     */
    __aicore__ inline void Process() {
        const uint32_t coreId = GetBlockDim();
        const uint32_t coreCount = tilingData_->coreCount;
        const uint32_t blockSize = tilingData_->blockSize;
        const uint32_t outTotal = tilingData_->outTotal;
        const uint32_t totalBlocks = (outTotal + blockSize - 1) / blockSize;

        for (uint32_t k = 0; k < tilingData_->blockNum; ++k) {
            const uint32_t blockId = coreId + k * coreCount;
            if (blockId >= totalBlocks) {
                break;
            }
            const uint32_t start = blockId * blockSize;
            uint32_t curSize = blockSize;
            if (start + curSize > outTotal) {
                curSize = outTotal - start;
            }
            ProcessBlock(start, curSize);
        }
    }

private:
    /**
     * @brief 广播索引映射：out 线性索引 -> self/other 线性索引
     *
     * 逐维计算：outCoord = (outIndex / outDimStride[d]) % outShape[d]，
     * 再 inCoord = outCoord % inShape[d]（inShape[d]==1 时为广播维，恒映射到 0），
     * 最后按内步长累加得到线性索引。
     */
    __aicore__ inline uint32_t MapToInputIndex(uint32_t outIndex,
                                               const uint32_t inShape[GCD123_DIM],
                                               const uint32_t inDimStride[GCD123_DIM]) const {
        uint32_t inIndex = 0;
        for (uint32_t d = 0; d < GCD123_DIM; ++d) {
            const uint32_t outCoord =
                (outIndex / tilingData_->outDimStride[d]) % tilingData_->outShape[d];
            const uint32_t inCoord = outCoord % inShape[d];
            inIndex += inCoord * inDimStride[d];
        }
        return inIndex;
    }

    /**
     * @brief 欧几里得算法求最大公约数（gcd(0, 0) = 0）
     */
    __aicore__ inline uint32_t Gcd(uint32_t a, uint32_t b) const {
        while (b != 0) {
            const uint32_t r = a % b;
            a = b;
            b = r;
        }
        return a;
    }

    /**
     * @brief 计算 out 的 [start, start + count) 区间
     */
    __aicore__ inline void ProcessBlock(uint32_t start, uint32_t count) {
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t outIndex = start + i;
            const uint32_t selfIndex =
                MapToInputIndex(outIndex, tilingData_->selfShape, tilingData_->selfDimStride);
            const uint32_t otherIndex =
                MapToInputIndex(outIndex, tilingData_->otherShape, tilingData_->otherDimStride);

            // float16 -> int32（float16 范围 ±65504，整数化无溢出风险）
            const int32_t selfValue = static_cast<int32_t>(static_cast<float>(selfGm_[selfIndex]));
            const int32_t otherValue = static_cast<int32_t>(static_cast<float>(otherGm_[otherIndex]));
            // GCD 定义在非负整数上，负数先取绝对值
            const uint32_t a = (selfValue < 0) ? static_cast<uint32_t>(-selfValue)
                                               : static_cast<uint32_t>(selfValue);
            const uint32_t b = (otherValue < 0) ? static_cast<uint32_t>(-otherValue)
                                                : static_cast<uint32_t>(otherValue);

            outGm_[outIndex] = static_cast<T>(static_cast<float>(Gcd(a, b)));
        }
    }

    Gcd123TilingData *tilingData_{nullptr};
    __gm__ T *selfGm_{nullptr};
    __gm__ T *otherGm_{nullptr};
    __gm__ T *outGm_{nullptr};
};

#endif  // GCD123_KERNEL_H

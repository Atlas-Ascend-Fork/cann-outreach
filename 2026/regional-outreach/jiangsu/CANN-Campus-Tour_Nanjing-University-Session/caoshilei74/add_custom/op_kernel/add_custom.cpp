/*
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "kernel_operator.h"

#include "add_custom_tiling.h"

using namespace AscendC;

// add_custom 算子 Kernel 实现: z = x + y
class CustomOp {
public:
    __aicore__ inline CustomOp() {}

    __aicore__ inline void Init(const __gm__ half *x, const __gm__ half *y, __gm__ half *z, uint32_t totalLen,
                                uint32_t blockDim, uint32_t calBlockNum, uint32_t totalBlockNum)
    {
        x_ = x;
        y_ = y;
        z_ = z;
        totalLen_ = totalLen;
        blockDim_ = blockDim;
        calBlockNum_ = calBlockNum;
        totalBlockNum_ = totalBlockNum;
    }

    __aicore__ inline void Process()
    {
        // 当前 AI Core 编号与 AI Core 总数
        uint32_t blockIdx = GetBlockIdx();
        uint32_t blockNum = GetBlockNum();

        // 分配本地内存（容量 = blockDim 个 half）
        LocalTensor<half> xLocal = AllocateTensor<half>(blockDim_);
        LocalTensor<half> yLocal = AllocateTensor<half>(blockDim_);
        LocalTensor<half> zLocal = AllocateTensor<half>(blockDim_);

        // 本 AI Core 负责的 block 范围: [startBlock, endBlock)
        uint32_t startBlock = blockIdx * calBlockNum_;
        uint32_t endBlock = (blockIdx + 1) * calBlockNum_;
        if (endBlock > totalBlockNum_) {
            endBlock = totalBlockNum_;
        }

        // 逐 block 执行: GM -> LM, 向量加法, LM -> GM
        for (uint32_t i = startBlock; i < endBlock; ++i) {
            uint32_t offset = i * blockDim_;
            uint32_t len = totalLen_ - offset;
            if (len > blockDim_) {
                len = blockDim_;
            }

            // 从 Global Memory 读取 x、y 到 Local Memory
            DataCopy(xLocal, x_ + offset, len);
            DataCopy(yLocal, y_ + offset, len);

            // 向量加法: z = x + y
            Add(zLocal, xLocal, yLocal, len);

            // 将结果写回 Global Memory
            DataCopy(z_ + offset, zLocal, len);
        }

        // 释放本地内存
        FreeTensor(xLocal);
        FreeTensor(yLocal);
        FreeTensor(zLocal);
    }

private:
    const __gm__ half *x_;    // 输入 x
    const __gm__ half *y_;    // 输入 y
    __gm__ half *z_;          // 输出 z
    uint32_t totalLen_;       // 总元素个数
    uint32_t blockDim_;       // 每个 block 的元素个数
    uint32_t calBlockNum_;    // 每个 AI Core 处理的 block 数
    uint32_t totalBlockNum_;  // 总 block 数
};

// 算子 Kernel 入口
extern "C" __global__ void __add_custom__(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling)
{
    auto *tilingData = static_cast<AddCustomTilingData *>(tiling);
    CustomOp op;
    op.Init(reinterpret_cast<const __gm__ half *>(x), reinterpret_cast<const __gm__ half *>(y),
            reinterpret_cast<__gm__ half *>(z), tilingData->totalVectorLen, tilingData->blockDim,
            tilingData->calBlockNum, tilingData->totalBlockNum);
    op.Process();
}

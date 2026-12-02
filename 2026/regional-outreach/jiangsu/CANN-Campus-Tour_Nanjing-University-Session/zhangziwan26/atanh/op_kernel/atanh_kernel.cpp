/**
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the MIT License.
 *
 * atanh_kernel.cpp
 *
 * atanh 算子 Kernel 侧实现（AscendC 编程模型）。
 *
 * 计算目标：对每个元素 x 求 atanh(x)。
 * 数学公式：atanh(x) = 0.5 * ln((1+x)/(1-x))，其中 x ∈ (-1, 1)。
 *
 * 实现方式：
 *   1. 按 Host 侧 tiling 的块划分，逐块把 GM 输入搬到 UB（CopyIn）；
 *   2. 在 UB 内用 AscendC MAdd 完成 4 步向量计算：
 *        tmp1 = 1 + x
 *        tmp2 = 1 - x
 *        tmp3 = tmp1 / tmp2
 *        tmp4 = ln(tmp3)
 *        out  = 0.5 * tmp4
 *      其中常量 1 与 0.5 预先 Fill 进 UB 常量缓冲区；
 *   3. 计算结果逐块搬回 GM（CopyOut）。
 *
 * 数据说明：输入输出均为 4 维 float16 张量（如 [N4, N3, N2, N1]），
 * ND 数据格式，按一维线性化后逐块处理，不依赖张量的维度信息。
 */

#include "kernel_operator.h"

#include "../op_host/atanh_tiling.h"

using namespace AscendC;

/* 单次 UB 迭代处理的元素上限，需与 Host 侧 ATANH_MAX_BLOCK_DIM 保持一致。 */
constexpr uint32_t ATANH_BLOCK_DIM = 1024;

/*
 * atanh 核函数。
 *
 * gmcInput  : 输入张量 GM 地址
 * gmcOutput : 输出张量 GM 地址
 * gmcTiling : Host 侧序列化好的 TilingData GM 地址
 */
extern "C" __aicore__ void atanh(GM_ADDR gmcInput, GM_ADDR gmcOutput, GM_ADDR gmcTiling)
{
    const auto *tilingData = reinterpret_cast<const atanh::TilingData *>(gmcTiling);

    /* 1. 确定当前 AICore 负责的元素范围。 */
    const uint32_t coreId = AscendC::TPipe::GetCoreId();
    const bool isLastCore = (coreId == tilingData->coreCount - 1);
    const uint64_t myCount =
        isLastCore ? tilingData->lastCoreCount : tilingData->perCoreCount;
    const uint64_t myOffset = static_cast<uint64_t>(coreId) * tilingData->perCoreCount;

    /* 2. 建立 GM 张量视图（只读输入 / 可写输出）。 */
    Tensor<half> inputTensor;
    Tensor<half> outputTensor;
    inputTensor.SetGlobalBuffer(gmcInput, myCount);
    outputTensor.SetGlobalBuffer(gmcOutput, myCount);

    /* 3. 申请 UB 本地张量：输入、输出、4 个中间量、2 个常量。 */
    LocalTensor<half> localIn;
    LocalTensor<half> localOut;
    LocalTensor<half> localTmp1;
    LocalTensor<half> localTmp2;
    LocalTensor<half> localTmp3;
    LocalTensor<half> localTmp4;
    LocalTensor<half> localOne;   // 常量 1.0
    LocalTensor<half> localHalf;  // 常量 0.5

    auto tQue =
        AllocTensor<Allocator::Allocator_A>(static_cast<uint32_t>(8 * ATANH_BLOCK_DIM * sizeof(half)));
    localIn.SetTensor(tQue);
    localOut.SetTensor(tQue + ATANH_BLOCK_DIM);
    localTmp1.SetTensor(tQue + 2 * ATANH_BLOCK_DIM);
    localTmp2.SetTensor(tQue + 3 * ATANH_BLOCK_DIM);
    localTmp3.SetTensor(tQue + 4 * ATANH_BLOCK_DIM);
    localTmp4.SetTensor(tQue + 5 * ATANH_BLOCK_DIM);
    localOne.SetTensor(tQue + 6 * ATANH_BLOCK_DIM);
    localHalf.SetTensor(tQue + 7 * ATANH_BLOCK_DIM);

    /* 4. 预填充常量缓冲区（只填一次，按最大块长）。 */
    Fill(localOne, static_cast<half>(1.0f), ATANH_BLOCK_DIM);
    Fill(localHalf, static_cast<half>(0.5f), ATANH_BLOCK_DIM);

    /* 5. 逐块处理：CopyIn -> 向量计算 -> CopyOut。 */
    uint32_t blockNum = static_cast<uint32_t>(myCount / tilingData->blockDim);
    for (uint32_t blockIdx = 0; blockIdx < blockNum; ++blockIdx) {
        const uint32_t offset = static_cast<uint32_t>(myOffset) + blockIdx * static_cast<uint32_t>(tilingData->blockDim);
        const uint32_t curBlockLen = static_cast<uint32_t>(tilingData->blockDim);

        CopyIn(localIn, inputTensor, offset, curBlockLen);

        /* tmp1 = 1 + x */
        MAdd<AddF16, InF16, InF16, OutF16>(localOne, localIn, localTmp1, curBlockLen);
        /* tmp2 = 1 - x */
        MAdd<SubF16, InF16, InF16, OutF16>(localOne, localIn, localTmp2, curBlockLen);
        /* tmp3 = tmp1 / tmp2 */
        MAdd<DivF16, InF16, InF16, OutF16>(localTmp1, localTmp2, localTmp3, curBlockLen);
        /* tmp4 = ln(tmp3) */
        MAdd<LogF16, InF16, OutF16>(localTmp3, localTmp4, curBlockLen);
        /* out = 0.5 * tmp4 */
        MAdd<MulF16, InF16, InF16, OutF16>(localTmp4, localHalf, localOut, curBlockLen);

        CopyOut(outputTensor, localOut, offset, curBlockLen);
    }

    /* 6. 处理最后一个可能不满的 block。 */
    if (tilingData->lastBlockLen < tilingData->blockDim) {
        const uint32_t offset =
            static_cast<uint32_t>(myOffset + (myCount - tilingData->lastBlockLen));
        const uint32_t curBlockLen = static_cast<uint32_t>(tilingData->lastBlockLen);

        CopyIn(localIn, inputTensor, offset, curBlockLen);

        MAdd<AddF16, InF16, InF16, OutF16>(localOne, localIn, localTmp1, curBlockLen);
        MAdd<SubF16, InF16, InF16, OutF16>(localOne, localIn, localTmp2, curBlockLen);
        MAdd<DivF16, InF16, InF16, OutF16>(localTmp1, localTmp2, localTmp3, curBlockLen);
        MAdd<LogF16, InF16, OutF16>(localTmp3, localTmp4, curBlockLen);
        MAdd<MulF16, InF16, InF16, OutF16>(localTmp4, localHalf, localOut, curBlockLen);

        CopyOut(outputTensor, localOut, offset, curBlockLen);
    }

    /* 7. 释放 UB。 */
    FreeTensor(tQue);
}

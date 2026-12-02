/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 *
 * This program is free software; you can redistribute it and/or modify it
 * under the terms and conditions of the Ubuntu License Version 10, which
 * is available at https://www.ubuntu.com/legal/terms-and-policies/
 * open-source-licences/ubuntu-license-10. If a copy of the license was
 * not distributed with this file, you can obtain one at
 * https://www.ubuntu.com/legal/terms-and-policies/open-source-licences/ubuntu-license-10.
 *
 * SPDX-License-Identifier: UPL-1.0
 */

#include "kernel_operator.h"
#include "add_custom_tiling.h"

// 双缓冲份数：搬运（MTE2/MTE3）与 Vector 计算（V）之间的流水缓冲数
constexpr int32_t BUFFER_NUM = 2;
// 编译期固定的每个分块长度（元素个数），需与 Host 侧 Tiling 的切分参数配套
constexpr uint32_t STATIC_TILE_LENGTH = 128;

// Kernel 侧算子实现类：将当前核负责的数据按 tileLength 分块，
// 通过双缓冲流水线完成 GM -> UB 搬运、逐元素加法、UB -> GM 回写。
template <uint32_t tileLength>
class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    __aicore__ inline void Init(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z,
                                uint32_t totalLength, uint32_t tileNum)
    {
        ascendc_assert(tileNum != 0, "tileNum can not be zero.\n");
        // 每个核负责的数据量 = 总数据量 / 核数
        this->blockLength = totalLength / AscendC::GetBlockNum();
        this->tileNum = tileNum;
        // 运行时每个分块长度 = 每核数据量 / 分块数 / 双缓冲份数，
        // 必须与模板参数 tileLength（编译期常量）一致
        uint32_t runtimeTileLength = this->blockLength / tileNum / BUFFER_NUM;
        ascendc_assert(runtimeTileLength == tileLength,
                       "runtime tileLength must match template tileLength.\n");

        // 各核按 blockLength 划分数据区间，设置本核可见的 GM 缓冲区
        xGm.SetGlobalBuffer((__gm__ DTYPE_X *)(x) + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y *)(y) + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        zGm.SetGlobalBuffer((__gm__ DTYPE_Z *)(z) + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
    }

    __aicore__ inline void Process()
    {
        int32_t loopCount = this->tileNum * BUFFER_NUM;

        // 分配 UB 本地缓冲区（x、y、z 各 tileLength 个元素）
        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
        AscendC::LocalTensor<DTYPE_X> xLocal = ubAllocator.Alloc<DTYPE_X, tileLength>();
        AscendC::LocalTensor<DTYPE_Y> yLocal = ubAllocator.Alloc<DTYPE_Y, tileLength>();
        AscendC::LocalTensor<DTYPE_Z> zLocal = ubAllocator.Alloc<DTYPE_Z, tileLength>();

        // 初始化流水事件标志：V 等待 MTE2（入），MTE3 等待 V（出）
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

        for (int32_t i = 0; i < loopCount; i++) {
            // 等待上一轮 MTE2 搬运完成，再启动本轮 GM -> UB 搬运
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);

            AscendC::DataCopy(xLocal, xGm[i * tileLength], tileLength);
            AscendC::DataCopy(yLocal, yGm[i * tileLength], tileLength);

            // 通知 Vector 可以计算；等待搬运完成
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            // 等待上一轮 MTE3 回写完成，再执行 Vector 计算
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

            // 逐元素加法：z = x + y
            AscendC::Add(zLocal, xLocal, yLocal, tileLength);

            // 通知 MTE3 可以回写；等待 Vector 计算完成
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

            // 本轮结果 UB -> GM 回写
            AscendC::DataCopy(zGm[i * tileLength], zLocal, tileLength);

            // 通知 Vector 下一轮可以安全覆盖本块 UB
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }

        // 循环结束，等待所有搬运与计算完成
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }

private:
    AscendC::GlobalTensor<DTYPE_X> xGm;
    AscendC::GlobalTensor<DTYPE_Y> yGm;
    AscendC::GlobalTensor<DTYPE_Z> zGm;
    uint32_t blockLength;
    uint32_t tileNum;
};

// 核函数入口：参数顺序固定为“输入、输出、workspace、tiling”，不可调整。
// DTYPE_X / DTYPE_Y / DTYPE_Z 由构建期根据 Host 原型注册的输入输出数据类型生成，
// 本工程注册为 float16。
extern "C" __global__ __aicore__ void add_custom(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z,
                                                 __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
    AscendC::InitSocState();

    // 注册默认 TilingData 结构体类型（标识使用标准 C++ 语法定义的结构体）
    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    // 解析 tiling 参数为结构体实例
    GET_TILING_DATA(tilingData, tiling);

    KernelAdd<STATIC_TILE_LENGTH> op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}

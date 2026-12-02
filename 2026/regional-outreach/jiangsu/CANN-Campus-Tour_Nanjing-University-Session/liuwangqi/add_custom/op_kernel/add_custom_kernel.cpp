// Copyright (c) 2026 Huawei Technologies Co., Ltd.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// add_custom kernel 实现（Ascend C 编程）：
//   - 逐元素加法 z = x + y
//   - float16 输入输出，ND 格式
//   - 使用向量 API：Load -> Add -> Store，按 tiling 划分的线程块并行处理

#include "kernel_operator.h"

#include "add_custom_tiling.h"

using namespace AscendC;

class AddCustomOp {
 public:
  __aicore__ inline AddCustomOp() {}

  __aicore__ inline void Init(GM_ADDR xAddr, GM_ADDR yAddr, GM_ADDR zAddr,
                              const add_custom_tiling::AddCustomTilingData &tiling) {
    xGM_.SetGlobalBuffer(xAddr);
    yGM_.SetGlobalBuffer(yAddr);
    zGM_.SetGlobalBuffer(zAddr);
    blockDim_ = tiling.blockDim;
    tailBlockLen_ = tiling.tailBlockLen;

    // 申请 L1 本地缓冲（x、y、z 各一个，每块最多处理 blockDim 个元素）
    const uint32_t bytes = blockDim_ * sizeof(THalf);
    xLocal_.SetLocalBuffer(this->GetLocalMem<1>(bytes));
    yLocal_.SetLocalBuffer(this->GetLocalMem<2>(bytes));
    zLocal_.SetLocalBuffer(this->GetLocalMem<3>(bytes));
  }

  __aicore__ inline void Process() {
    const uint32_t blockNum = GetBlockNum();
    const uint32_t blockIdx = GetBlockIdx();
    // 尾块处理 tailBlockLen 个元素（无尾块时 tailBlockLen = 0），其余块处理 blockDim 个
    const uint32_t curBlockLen =
        (blockIdx == blockNum - 1 && tailBlockLen_ != 0) ? tailBlockLen_ : blockDim_;
    if (curBlockLen == 0) {
      return;
    }
    const uint32_t blockStart = blockIdx * blockDim_;

    // 1. 从全局内存 Load x、y 到 L1
    Load(xLocal_, xGM_, blockStart, curBlockLen);
    Load(yLocal_, yGM_, blockStart, curBlockLen);
    // 2. 向量加法 z = x + y
    Add(zLocal_, xLocal_, yLocal_);
    // 3. 结果 Store 回全局内存
    Store(zGM_, zLocal_, blockStart, curBlockLen);
  }

 private:
  GM<THalf> xGM_;
  GM<THalf> yGM_;
  GM<THalf> zGM_;
  LocalTensor<THalf> xLocal_;
  LocalTensor<THalf> yLocal_;
  LocalTensor<THalf> zLocal_;
  uint32_t blockDim_{0};
  uint32_t tailBlockLen_{0};
};

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace,
                                                 GM_ADDR tiling) {
  (void)workspace;
  auto *tilingData = GetTilingData<add_custom_tiling::AddCustomTilingData>(tiling);
  if (tilingData == nullptr) {
    return;
  }
  AddCustomOp op;
  op.Init(x, y, z, *tilingData);
  op.Process();
}

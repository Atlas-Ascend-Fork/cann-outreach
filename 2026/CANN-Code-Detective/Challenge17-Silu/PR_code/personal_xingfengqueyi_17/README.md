# Challenge17 · SiLU 算子实现（xingfengqueyi，个人开发者）

## 功能

逐元素 SiLU（Sigmoid Linear Unit）：`y = x * sigmoid(x) = x / (1 + exp(-x))`。
输入 `x` 与输出 `y` 同 dtype（float32 / float16）、同形状 `(8, 2048)`，ND 格式；无属性。

## 实现要点

1. **输出 Tensor 复用为中间结果**：`Sigmoid<T, false>(yLocal, xLocal, count)` 直接把 sigmoid 结果写入 VECOUT 队列的输出 buffer（`isReuseSource=false` 保证 `xLocal` 仍是原始 x），随后 `Mul(yLocal, yLocal, xLocal, count)` 原地完成 `y = sigmoid(x) * x`。全程不需要 `TBuf<VECCALC>` 临时 Tensor，UB 只保留输入、输出两条队列。
2. **单输入双缓冲流水**：一条 `TQue<VECIN>`（x）+ 一条 `TQue<VECOUT>`（y），`BUFFER_NUM = 2` 构成 Double Buffer；`CopyIn → Compute → CopyOut` 三段式推进。
3. **Tiling**：`totalNum` 由输入 shape 逐维相乘；dtype 选择模板实例（float16 → `SILU_TPL_SCH_MODE_0`，float32 → `SILU_TPL_SCH_MODE_1`）；`blockFactor = CeilAlign(CeilDiv(totalNum, AIV 核数), 32B 对齐元素数)`；`ubFactor` 按“输入/输出 2 条队列 × 双缓冲”的 UB 预算向下对齐切块，并预留 32KB 防止队列/事件开销越界；workspace = 0。
4. **多核与尾块收敛**：GM 起始地址按 `blockFactor * GetBlockIdx()` 偏移，末核按剩余元素数截断；核内按 `ubFactor` 推进，末块按剩余元素数收敛。搬运统一使用 `DataCopyPad`，即使尾块不是 32B 对齐也不会丢数或越界。
5. **32B 对齐保障**：`ubLength_` 既是 UB 队列 buffer 的字节数，又是核内 GM 块步长，因此 kernel 侧把它向上对齐到 `32 / sizeof(T)` 个元素、`InitBuffer` 的字节数再向上对齐到 32B；host 侧 `ubFactor` 也不再被 `totalNum` 钳制而破坏对齐。
6. **精度**：fp32 输出与 `x / (1 + exp(-x))` 的 float64 参考相比，16384 个元素最大绝对误差 9.54e-7、最大相对误差 1.87e-7；fp16 走 `AscendC::Sigmoid` 的高精度路径，与 float64 参考转 fp16 相比最大 2 ULP，无 NaN/Inf。

## 评审意见处理（第二轮）

针对平台自动化审查提出的 5 条建议，本轮逐条落实并附回归验证：

| # | 意见位置 | 处理方式 |
|---|---------|---------|
| 1 | `examples/sample_support.h`：Tensor/TensorList 持有裸句柄却未禁用拷贝，double free | 显式 `= delete` 拷贝构造/拷贝赋值，补 `noexcept` 移动构造与移动赋值（句柄 `std::exchange` 取走后置空源对象），析构改走幂等的私有 `release()`；`TensorList` 析构补判空 |
| 2 | `op_kernel/silu.h`：`InitBuffer` 字节数可能非 32B 对齐 | 新增 `UB_BLOCK_BYTES = 32`：`ubLength_` 向上对齐到 `32 / sizeof(T)` 元素（同时保证 GM 块步长对齐），两个队列的 buffer 字节数再向上对齐到 32B |
| 3 | `tests/ut/common/infershape_case_executor.cpp`：未判空即解引用调用 | `DO_INFERSHAPE` 宏内对 `spaceRegistry`、`GetOpImpl` 返回值、`infer_shape` 函数指针三处 `ASSERT_NE(..., nullptr)`，失败信息带算子名，避免 SIGSEGV |
| 4 | `tests/ut/op_kernel/test_silu.cpp`：无数值断言且导出未初始化缓冲 | 输出 GM 先 `memset(0xFF)`（float 下为 NaN），kernel 跑完做 float64 参考的逐点断言并校验 `ofstream` 写盘；另补 `silu(0)=0`、`silu(±1)` 已知点断言 |
| 5 | `tests/ut/op_host/test_silu_tiling.cpp`：尾块/多核/fp16 路径覆盖不足 | host UT 由 2 条扩到 6 条（非 32B 对齐尾块 1001、总量小于核数 3、fp16 三维 11655、非法 dtype）；kernel UT 由 1 条扩到 4 条（单核 16K、多核非对齐尾块、总量小于核数、fp16 16 核尾核不满） |

顺带加固：`op_host/silu_tiling.cpp` 增加 dtype 白名单（仅 `DT_FLOAT` / `DT_FLOAT16`，其它返回 `GRAPH_FAILED`），并移除会破坏 32B 元素对齐的 `ubFactor > totalNum` 钳制。

## 验证

- **CANNJudge 判题机 Challenge17-SiLU**：**PASS**（提交 ID `6b191e4085ad43bbe09bcae3`，2/2 测试点，precision_ratio = 1，平台原值耗时 20.64s / 17.01s）。
- **本地 WSL Ubuntu 22.04（CANN 9.1.0，CPU 仿真，无 NPU）**，本轮评审修复后重跑：
  - `bash build.sh -j8` 编译打包通过，kernel binary 与 `custom_opp_*.run` 正常生成；
  - `bash build.sh -u -j8`：op_host tiling UT **6/6 PASS**、op_kernel CPU 仿真 UT **4/4 PASS**、`samples/sample.py verify` 输出 `PASS: y.bin, mismatched=0/16384`；
  - 负向验证（确认新增用例确实能捕获回归）：移除 dtype 白名单后 `silu_5` FAILED；把 kernel 的 `blockOffset` 置 0 后 3 条多核 kernel 用例 FAILED（首处 mismatch 定位到 `index 256`）；
  - fp16 单独 CPU 仿真：与 float64 参考转 fp16 对比最大 2 ULP，无 NaN/Inf。
- 说明：本地环境为 CANN 9.1.0，判题机为 CANN 9.0.0；`AscendC::Sigmoid` / `DataCopyPad` 均为各版本共有的 Ascend C 接口。

## 交付内容

`code/silu/` 为开源仓规范化算子包：

```
code/silu/
├── CMakeLists.txt
├── build.sh
├── op_host/        # silu_def.cpp / silu_infershape.cpp / silu_tiling.cpp
├── op_kernel/      # silu.h / silu.cpp / silu_tiling_data.h / silu_tiling_key.h
├── examples/       # aclnn 调用示例
├── samples/        # case.json / reference.py / sample.py
└── tests/ut/       # op_host tiling UT + op_kernel CPU 仿真 UT
```

提交信息：个人开发者 `xingfengqueyi`，CLA 邮箱 `772419912@qq.com`。

AI 参与：是。AI Agent 平台 ZCode；AI 模型 deepseek-v4.1-flash-1017。

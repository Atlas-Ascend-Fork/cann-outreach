# Challenge18 · Gelu 算子实现（xingfengqueyi，个人开发者）

## 功能

逐元素 Gelu（Gaussian Error Linear Unit）的 tanh 近似：

```text
y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
```

输入 `x` 与输出 `y` 同 dtype（float32 / float16）、同形状 `(8, 2048)`，ND 格式；无属性。

## 实现要点

1. **全链路复合计算**：`Mul` 求 `x^3` → `Duplicate` 广播 `0.044715` → `Mul` + `Add` 完成
   `x + 0.044715 * x^3` → `Duplicate` 广播 `sqrt(2/pi)` → `Mul` → 高阶 `Tanh` →
   `Duplicate` 广播 `1.0`/`0.5` → `Add`/`Mul` 完成 `(tanh + 1) * x * 0.5`。
2. **两块 TBuf 复用**：`tmpBufA` 存多项式/中间结果；`tmpBufB` 先作为常量广播向量，
   `Tanh` 时复用为 `sharedTmpBuffer`（`Tanh` 要求 src/dst/tmp 地址不重叠），
   `Tanh` 后再依次广播 `1.0`/`0.5`。常量只占一块临时 Tensor，控制 UB 占用。
3. **Tanh 临时空间**：fp32 的 `Tanh` 内部需要 1 份 float，fp16 需要 2 份 float；
   `tmpBufB` 按 `max(ubFactor, 32) * tanhTmpBytes` 申请，小 shape 也至少留一个 32 元素 block。
4. **Tiling**：`totalNum` 由输入 shape 逐维相乘；dtype 选择模板实例
   （float16 → `GELU_TPL_SCH_MODE_0`，float32 → `GELU_TPL_SCH_MODE_1`）；
   `blockFactor = CeilAlign(CeilDiv(totalNum, AIV 核数), 32B 对齐元素数)`；
   `ubFactor` 按“输入/输出 2 条队列 × 双缓冲 + tmpBufA + tmpBufB”的 UB 预算向下对齐切块，
   并预留 32KB 防止队列/事件开销越界；workspace = 0。
5. **多核与尾块收敛**：GM 起始地址按 `blockFactor * GetBlockIdx()` 偏移，末核按剩余元素数截断；
   核内按 `ubFactor` 推进，末块按剩余元素数收敛。搬运统一使用 `DataCopyPad`，
   即使尾块不是 32B 对齐也不会丢数或越界。
6. **dtype 白名单**：仅支持 `DT_FLOAT` / `DT_FLOAT16`，其它 dtype 返回 `GRAPH_FAILED`。

## 验证

- **本地 WSL Ubuntu 22.04（CANN 9.2.1，CPU 仿真，无 NPU）**：
  - `bash build.sh -j4`：编译打包通过，生成 `custom_opp_ubuntu_x86_64.run` 与
    `ascend910b` kernel binary；
  - `NLOHMANN_JSON_INCLUDE_DIR=<json> GTEST_SOURCE_DIR=<googletest> bash build.sh -u -j4`：
    op_host tiling UT **6/6 PASS**、外层 op_kernel CPU 仿真 UT **4/4 PASS**、
    `samples/sample.py verify` 输出 `PASS: y.bin, mismatched=0/16384`；
  - 说明：`code/gelu/README.md` 中“默认 -u 跳过内层数值断言”指 `ENABLE_INNER_KERNEL_UT` 控制的内层 fixture；
    本工程 `tests/ut/run.sh` 默认直接运行外层 `gelu_op_kernel_ut`，因此 4/4 是外层 kernel UT 的结果，
    与内层 fixture 开关不冲突；
  - kernel UT 覆盖 fp32/fp16 模板实例、非 32B 对齐尾块、总量小于核数、多核尾核不满，
    并对每个用例做 float64 参考的逐点数值断言。
- **CANNJudge 判题机 Challenge18-GeluCustom**：**PASS**（提交 ID `1978239`，**2/2 测试点通过**，
  输出错误占比 0.00%，用时 11.23μs / 17.00μs）。
  提交记录：https://cannjudge.cn/cann_code_detective/challenge18-gelu/gelu/submission/6b2165b185ad43bbe0b07bbf

## 交付内容

`code/gelu/` 为开源仓规范化算子包：

```text
code/gelu/
├── CMakeLists.txt
├── build.sh
├── op_host/        # gelu_def.cpp / gelu_infershape.cpp / gelu_tiling.cpp
├── op_kernel/      # gelu.h / gelu.cpp / gelu_tiling_data.h / gelu_tiling_key.h
├── examples/       # aclnn 调用示例
├── samples/        # case.json / reference.py / sample.py
└── tests/ut/       # op_host tiling UT + op_kernel CPU 仿真 UT
```

提交信息：个人开发者 `xingfengqueyi`，CLA 邮箱 `772419912@qq.com`。

AI 参与：是。AI Agent 平台 ZCode；AI 模型 deepseek-v4.1-flash-1017。

# add_custom 算子

## 1. 算子功能

`add_custom` 使用 Ascend C 编程语言实现，对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`。

- 数学公式：`z = x + y`
- Shape：2 维 `[N2, N1]`，`x`、`y`、`z` 形状相同
- 数据类型：`float16`
- 数据格式：`ND`
- 实现方式：单核执行，Kernel 侧采用 `TQue` 队列 + double buffer（`BUFFER_NUM=2`），按 `tileNum` 分片完成 CopyIn → Compute（向量 `Add` 指令）→ CopyOut 流水

## 2. 适用环境

- 硬件：Atlas 300I/300T 等搭载昇腾 AI Core（示例以 `ascend910` 为主频模型）的设备
- 软件要求：
  - Linux（aarch64/x86_64）+ CMake ≥ 3.16 + GCC（C++14）
  - CANN Toolkit（含 `ccec` 编译器、`libascendcl`、头文件 `register/`、`kernel_tiling/` 等），默认安装路径 `/usr/local/Ascend/ascend-toolkit/latest`，可通过 `cmake -DASCEND_PATH=<path>` 或环境变量覆盖
  - Python 3 + numpy（用于生成测试数据与结果校验）

## 3. 工程结构

```
add_custom/
├── op_host/
│   ├── add_custom.cpp          # Host 侧：算子注册、shape 推导、tiling 计算
│   └── add_custom_tiling.h     # tiling 数据结构（Host/Kernel 共用）
├── op_kernel/
│   └── add_custom.cpp          # Kernel 侧：Ascend C 设备代码（KernelAdd）
├── scripts/
│   ├── gen_data.py             # 生成测试数据 x.bin / y.bin / expected.bin
│   ├── verify_result.py        # 校验算子输出 result.bin 与期望值
│   └── run_test.sh             # 构建 + 生成数据 + 校验的端到端脚本
├── build.sh                    # 构建入口
├── CMakeLists.txt              # 构建配置（host 动态库 + ccec 编译 kernel）
└── README.md
```

## 4. 编译命令

```bash
# 默认 CANN 路径 /usr/local/Ascend/ascend-toolkit/latest
bash build.sh

# 指定 CANN 路径
bash build.sh            # 先在 CMakeLists.txt 中修改 ASCEND_PATH，或：
cmake -B build -DASCEND_PATH=/path/to/ascend-toolkit/latest && cmake --build build

# 清理
bash build.sh -c
```

构建产物：`libadd_custom.so`（Host 侧算子库）与 `add_custom.o`（AI Core 可执行目标）。

## 5. 验证方法

```bash
# 一键流程（构建 → 生成数据 → 提示执行 → 校验）
bash scripts/run_test.sh 2,8
```

分步执行：

1. 生成测试数据（2 维 shape，默认 `2,8`）：
   ```bash
   python3 scripts/gen_data.py --shape 2,8 --out data
   ```
2. 在昇腾目标环境中执行算子（加载 `libadd_custom.so` 与 `add_custom.o`，以 `data/x.bin`、`data/y.bin` 为输入），将输出 `z` 保存为 `data/result.bin`。
3. 校验结果（与期望值 `x + y` 比对，容差 `rtol/atol = 1e-3`）：
   ```bash
   python3 scripts/verify_result.py --data-dir data --result data/result.bin
   ```
   输出 `PASS: result matches expected (z = x + y)` 即验证通过。

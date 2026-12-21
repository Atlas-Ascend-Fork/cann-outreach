# add_custom 算子（Ascend C）

对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`：

```
z = x + y
```

- 输入：`x`、`y`，Shape 均为 2 维 `[N2, N1]`
- 输出：`z`，Shape 为 `[N2, N1]`
- 数据类型：float16（FP16），ND 数据格式
- 约束：要求 `x`、`y` 的 Shape 相同；若不同，Host 侧 Shape 校验报错返回。

## 适用环境

| 项目 | 要求 |
| --- | --- |
| CANN | 8.0 及以上（含 toolkit 与 kernels 包） |
| 硬件/仿真 | Ascend HD（如 910）NPU，或 CANN 模拟执行（simulator） |
| 编译器 | CANN toolkit 内置 bisheng（`ascendc`）编译器 |
| 构建工具 | CMake >= 3.16，make，bash |
| 操作系统 | Linux（x86_64 / aarch64） |

环境变量（编译前必须 source）：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

## 工程结构

```
add_custom_op/
├── CMakeLists.txt            # 构建配置
├── build.sh                  # 构建入口（一键编译）
├── README.md
├── op_host/                  # Host 侧：算子注册、Shape/DataType 推导、Tiling、AI CPU 回退实现
│   ├── add_custom_host.cpp
│   ├── add_custom_cpu.cpp
│   └── add_custom_tiling.h   # Tiling 结构体与关键宏（host/kernel 共享）
├── op_kernel/                 # Kernel 侧：NPU 上的逐元素加法实现
│   ├── add_custom_kernel.cpp
│   └── add_custom_kernel.h
└── scripts/                  # 辅助脚本与测试/验证脚本
    ├── build_and_test.sh     # 编译 + 仿真验证一键脚本
    ├── run_test.py             # 单算子仿真验证（pyACL）
    └── verify_output.py     # 结果校验（与 numpy 参考实现对比）
```

## 编译命令

方式一：一键脚本（推荐）：

```bash
cd add_custom_op
./build.sh
```

方式二：直接使用 CMake：

```bash
mkdir build && cd build
cmake .. -DAscend_Cann_DIR=/usr/local/Ascend/ascend-toolkit/latest
make -j$(nproc)
```

编译产物为 `cmake-build/out/AddCustom_op_kernel.so`（算子包，位于 `cmake-build/out/` 下）。

## 验证方法

前提：`source /usr/local/Ascend/ascend-toolkit/set_env.sh` 已执行。

方式一：一键脚本（自动安装算子包并用 pyACL 仿真验证）：

```bash
cd add_custom_op
./scripts/build_and_test.sh
```

方式二：手动验证：

1. 安装算子包：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd cmake-build/out
cp AddCustom_op_kernel.so /usr/local/Ascend/ascend-toolkit/latest/opp/kernel/ascend/$(uname -m)/linux-$(uname -m)/ 2>/dev/null || \
  cp AddCustom_op_kernel.so $(dirname $(find / -name libascendcl.so 2>/dev/null | head -n1))/../kernel/ascend/ 2>/dev/null || true
```

2. 运行单算子仿真验证（float16，形状 [2,4]）：

```bash
python3 scripts/run_test.py --shape 2,4
```

3. 随机数据精度校验：

```bash
python3 scripts/verify_output.py --shape 8,16 --seed 42
```

预期输出均包含 `TEST PASSED`。
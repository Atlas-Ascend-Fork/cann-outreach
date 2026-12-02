# add_custom 算子

## 1. 算子功能

`add_custom` 算子使用 Ascend C 编程语言实现，对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`：

```
z = x + y
```

- **输入**：`x`、`y`，2 维张量（如 `[N2, N1]`），数据类型 `float16`，数据格式 `ND`
- **输出**：`z`，形状与输入相同，数据类型 `float16`，数据格式 `ND`

## 2. 工程结构

```
add_custom
├── CMakeLists.txt            # 工程顶层 CMake 配置（声明算子包）
├── build.sh                  # 构建入口脚本
├── op_host
│   ├── CMakeLists.txt        # Host 侧构建配置
│   └── add_custom.cpp        # 算子原型注册、shape/数据类型推导、Tiling 实现
├── op_kernel
│   ├── CMakeLists.txt        # Kernel 侧构建配置
│   ├── add_custom_tiling.h   # Host 与 Kernel 共用的 Tiling 数据结构定义
│   └── add_custom.cpp        # 核函数实现（双缓冲分块计算）
├── scripts
│   └── run_test.py           # 验证脚本（与 torch 结果比对）
└── README.md
```

## 3. 适用环境

- CANN 软件包（含 ASC CMake modules，`npu_op_*` 系列接口）
- Atlas A2 系列等 AI 处理器（默认构建目标 `ascend910b`，可通过构建参数替换）
- Linux 环境，已安装 CMake >= 3.19、GCC，并配置 CANN 环境变量（`set_env.sh` / `ASCEND_HOME_PATH`）

## 4. 编译命令

```bash
bash build.sh                # 默认目标 ascend910b
bash build.sh ascend910b     # 指定目标 AI 处理器系列
```

或手动执行：

```bash
cmake -S . -B build -DASCEND_SOC_SERIES=ascend910b
cmake --build build --target binary package --parallel 8
```

编译成功后，`build/` 目录下生成 `.run` 格式的算子安装包。安装到 CANN 目录：

```bash
./build/custom_opp_*.run
```

安装后算子部署在 `$ASCEND_OPP_PATH/vendors/customize/` 下。

## 5. 验证方法

1. 参考第 4 节编译并安装算子包，正确设置 `LD_LIBRARY_PATH`（含 `op_api/lib`）。
2. 运行验证脚本：

```bash
python3 scripts/run_test.py
```

脚本会构造 2 维 `[N2, N1]` 的 `float16` 张量 `x`、`y`，调用 `add_custom` 算子计算 `z`，并与 CPU 侧参考结果（逐元素相加）逐项比对，输出 `PASS`/`FAIL`。

> 本工程为算子开发交付物，验证脚本需在装有对应 NPU 与 CANN 环境的机器上执行。

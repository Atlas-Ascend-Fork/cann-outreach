# add_custom 算子工程

基于 **Ascend C** 编程语言实现的自定义算子工程。

## 1. 算子功能

`add_custom` 对两个输入张量 `x`、`y` 执行**逐元素加法**，返回结果张量 `z`：

```
z = x + y
```

### 算子规格

| 项目 | 说明 |
| --- | --- |
| 算子名称 | add_custom |
| 算子类型（OpType） | AddCustom |
| 输入 | x、y，两个同形状张量 |
| 输出 | z，与输入 x 同形状 |
| 数据类型 | float16（half） |
| 数据格式 | ND |
| 形状 | 2 维，如 [N2, N1] |
| Kernel 实现范式 | 矢量计算 + 多核并行 + 双缓冲流水（DataCopy / Add） |

### Tiling 约束

Host 侧 Tiling 与 Kernel 侧常量需满足配套关系：

```
totalLength / NUM_BLOCKS / TILE_NUM / BUFFER_NUM == STATIC_TILE_LENGTH
```

默认配置 `NUM_BLOCKS=8`、`TILE_NUM=8`、`BUFFER_NUM=2`、`STATIC_TILE_LENGTH=128`，
对应 `totalLength = 16384`（如 `[8, 2048]`）。如需支持其他形状，请同步调整
`op_host/add_custom.cpp` 中的 `NUM_BLOCKS` / `TILE_NUM` 与
`op_kernel/add_custom.cpp` 中的 `STATIC_TILE_LENGTH`，使上式成立。

## 2. 工程结构

```
add_custom
├── CMakeLists.txt              # 顶层构建配置：声明算子包、加载 ASC CMake modules
├── build.sh                    # 构建入口脚本
├── README.md                   # 本文档
├── op_host                     # Host 侧实现
│   ├── CMakeLists.txt          # Host 侧构建配置（代码生成 + 编译 Tiling/ACLNN 库）
│   ├── add_custom_tiling.h     # Host/Kernel 共享的 Tiling 数据结构
│   └── add_custom.cpp          # 算子原型注册、Shape/DataType 推导、Tiling 实现
├── op_kernel                   # Kernel 侧实现
│   ├── CMakeLists.txt          # Kernel 侧构建配置
│   └── add_custom.cpp          # Ascend C 核函数（多核并行 + 双缓冲流水）
└── scripts                     # 辅助脚本及测试/验证脚本
    ├── run_test.sh             # 验证辅助脚本（调用 Python 验证脚本）
    └── test_add_custom.py      # 功能验证脚本（NPU 运行并与 CPU 参考结果对比）
```

## 3. 适用环境

| 项目 | 要求 |
| --- | --- |
| CANN 软件包 | 提供 ASC CMake modules（`npu_op_*` 系列接口，`find_package(ASC REQUIRED)` 可找到） |
| AI 处理器 | Atlas A2 系列（默认 `Ascend910B`），其他系列可通过 `-DASCEND_SOC_SERIES` / `-t` 指定 |
| 操作系统 | Linux |
| 构建工具 | CMake >= 3.19 |
| 验证依赖 | Python 3 + torch + torch_npu + numpy |

## 4. 编译命令

先加载 CANN 环境变量，再执行构建入口脚本：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 默认构建（目标 Ascend910B，产物输出到 build/ 目录）
./build.sh

# 指定目标 AI 处理器系列
./build.sh -t Ascend310B

# 指定构建目录
./build.sh -b my_build
```

构建完成后，算子包（run 形态）输出到 `build/` 目录。

如需手动执行 CMake 两步流程，等价命令为：

```bash
cmake -S . -B build -DASCEND_SOC_SERIES=Ascend910B -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## 5. 验证方法

测试/验证脚本统一位于 `scripts/` 目录：

```bash
# 方式一：使用封装脚本（默认形状 [8, 2048]）
bash scripts/run_test.sh

# 方式二：指定形状直接运行 Python 验证脚本
python3 scripts/test_add_custom.py --op-pkg-path build --shape 8 2048
```

验证流程：

1. 在 NPU 上构造 `[N2, N1]`、float16 的随机张量 `x`、`y`；
2. 调用 `add_custom` 算子得到 `z`；
3. 用 CPU 以 float32 计算参考结果 `z_ref = x + y`；
4. 对比 NPU 结果与参考结果，输出最大绝对误差及 `PASS` / `FAIL`。

注意：验证形状需满足第 1 节所述的 Tiling 约束（默认配置下 totalLength = 16384）。

## 6. 交付文件清单

| 文件 | 说明 |
| --- | --- |
| `CMakeLists.txt` | 顶层构建配置 |
| `build.sh` | 构建入口脚本 |
| `README.md` | 本文档 |
| `op_host/CMakeLists.txt` | Host 侧构建配置 |
| `op_host/add_custom_tiling.h` | 共享 Tiling 数据结构 |
| `op_host/add_custom.cpp` | Host 侧实现（原型注册 / 推导 / Tiling） |
| `op_kernel/CMakeLists.txt` | Kernel 侧构建配置 |
| `op_kernel/add_custom.cpp` | Kernel 侧 Ascend C 实现 |
| `scripts/run_test.sh` | 验证辅助脚本 |
| `scripts/test_add_custom.py` | 功能验证脚本 |

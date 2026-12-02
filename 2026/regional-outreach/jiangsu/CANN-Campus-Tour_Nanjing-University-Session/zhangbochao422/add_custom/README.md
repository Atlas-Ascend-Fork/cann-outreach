# add_custom 自定义算子

基于 Ascend C 编程语言实现的自定义算子 `add_custom`，对两个输入张量 `x`、`y`
执行**逐元素加法**，返回结果张量 `z`。

## 1. 算子功能

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom` |
| 数学公式 | `z = x + y`（逐元素加法） |
| 输入 | `x`：`float16`，2 维 `[N2, N1]`，ND 格式 |
| 输入 | `y`：`float16`，2 维 `[N2, N1]`，ND 格式（与 `x` 同形状） |
| 输出 | `z`：`float16`，2 维 `[N2, N1]`，ND 格式 |
| 实现语言 | Ascend C（kernel 侧）+ C++（host 侧） |

Kernel 侧使用 `TQueues`（`DefaultCopyIn` / `DefaultCopyOut`）自动搬运
GM→UB / UB→GM 数据，按 block 分块调用 Ascend C 的 `Add` 算子完成计算；
host 侧通过 tiling 将张量按 `blockLen = 256` 个元素划分为若干 block，
并随算子描述一起下发给 kernel。

## 2. 工程结构

```
add_custom/
├── build.sh                  # 构建入口（cmake 配置 + 编译）
├── CMakeLists.txt            # 顶层构建配置（定位 CANN 工具链、包含子目录）
├── README.md                 # 本说明文档
├── op_host/                  # Host 侧实现
│   ├── CMakeLists.txt        # host 插件库构建配置
│   ├── add_custom.cpp        # 算子定义与注册（输入/输出、shape/dtype/format 推断）
│   ├── add_custom_tiling.h   # tiling 数据结构（host / kernel 共享）
│   └── add_custom_tiling.cpp # tiling 计算实现
├── op_kernel/                # Kernel 侧实现
│   ├── CMakeLists.txt        # kernel 库构建配置
│   └── add_custom.cpp        # Ascend C kernel（TQueues + Add）
└── scripts/                  # 辅助脚本与验证脚本
    ├── config.yaml           # op-build 构建配置（辅助构建路径使用）
    ├── config_hardware.py    # 目标硬件（SoC）配置
    ├── op_build.py           # 辅助构建脚本（委托 CANN op-build 工具）
    └── op_test.py            # 算子验证脚本（与 NumPy 参考实现比对）
```

## 3. 适用环境

| 项目 | 要求 |
| --- | --- |
| 操作系统 | Linux（x86_64 或 aarch64） |
| 芯片 | Ascend 310P3 / Ascend 910B 系列（以实际环境为准，可用 `npu-smi info` 查看） |
| CANN 版本 | CANN 8.x（Ascend C 自定义算子，aclnn/opapi 接口） |
| 编译器 | CMake ≥ 3.13、gcc（C++17） |
| Python | Python 3（验证脚本依赖 `numpy`、CANN 自带的 `acl` / `aclnn` python 接口） |

## 4. 编译命令

编译前请先加载 CANN 环境变量（路径以实际安装为准）：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.bash
```

**方式一：build.sh（推荐，构建入口）**

```bash
cd add_custom
./build.sh                      # 默认 Release，自动探测 SoC
./build.sh Ascend310P3 Release  # 指定目标 SoC 与构建类型
```

**方式二：手工 cmake**

```bash
cd add_custom
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCANN_CTK_HOME=$CANN_CTK_HOME
cmake --build build -j
```

**方式三：辅助构建脚本（委托 CANN op-build 工具）**

```bash
cd add_custom
python3 scripts/op_build.py --build --soc_version=Ascend310P3
python3 scripts/op_build.py --clean     # 清理构建产物
```

构建产物输出在 `build/op_host/` 与 `build/op_kernel/` 下（`libadd_custom.so`）。

> 注意：CMake 中的 CANN 头文件/库路径按 CANN 8.x 标准目录布局
> （`$CANN_CTK_HOME/<arch>/ascend/include|lib64`）给出；若实际安装的
> 目录布局或库名有差异，请按安装文档微调顶层 `CMakeLists.txt` 中的
> `CANN_INCLUDE_ROOT` / `CANN_LIB_ROOT` / `ASCEND_C_INCLUDE` 及
> `op_host/CMakeLists.txt` 中的链接库名。

## 5. 验证方法

验证脚本统一放在 `scripts/` 下。构建完成后，在 NPU 环境上执行：

```bash
cd add_custom
source /usr/local/Ascend/ascend-toolkit/set_env.bash

# 默认验证：shape [1024, 256]，float16，与 NumPy 参考实现比对
python3 scripts/op_test.py

# 指定形状、随机种子与容差
python3 scripts/op_test.py --shape 512,1024 --seed 42 --rtol 1e-2 --atol 1e-2
```

脚本流程：
1. 生成两组随机 `float16`、2 维 `[N2, N1]` ND 张量 `x`、`y`；
2. 调用构建好的 `add_custom` 算子得到 `z`；
3. 以 NumPy（float32 累加后转回 float16）作为参考实现计算期望值；
4. 逐元素比对（默认 `rtol=1e-2, atol=1e-2`），全部满足则输出 `[PASS]`，
   否则输出 `[FAIL]` 及最大偏差。

> 注意：`scripts/op_test.py` 中 `aclnn` 的具体绑定名称（如
> `aclnn.add_custom` / `aclnn.add_custom_get_workspace_size`）随 CANN
> 版本略有差异，请在你的 CANN 环境中按 aclnn python 接口的实际命名
> 对齐 `run_add_custom()` 中的调用。

## 6. 约束说明

- 仅支持 `float16` 数据类型、2 维 `[N2, N1]` 形状、ND 数据格式；
  `x` 与 `y` 形状必须一致（host 侧 shape 推断以 `x` 为准）。
- tiling 以 `blockLen = 256` 个元素为基本分块，最后一个 block 允许更小，
  kernel 侧对尾块做了单独处理。

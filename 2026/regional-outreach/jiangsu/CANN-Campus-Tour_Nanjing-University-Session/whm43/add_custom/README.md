# AddCustom 算子（add_custom）

基于昇腾 Ascend C 实现的逐元素加法自定义算子。

## 1. 算子功能

对两个形状相同的输入张量 `x`、`y` 执行逐元素加法，得到同形状、同数据类型的输出张量 `z`：

```
z = x + y
```

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom`（OpDef 类名 `AddCustom`） |
| 输入 | `x`、`y`，2 维张量 |
| 输出 | `z`，2 维张量，形状与数据类型同 `x` |
| Shape | 2 维，如 `[N2, N1]`（任意满足 `N2 * N1 > 0` 的规模） |
| 数据类型 | `float16` |
| 数据格式 | `ND` |
| 计算平台 | 昇腾 AI Core（Vector 单元） |
| 多核策略 | 按 AI Core 数量（默认 8 核）将总数据量连续切分，每核独立处理自己的区段，末核处理余数 |

## 2. 工程结构

```
add_custom
├── CMakeLists.txt             # 顶层构建配置：声明算子包、添加子目录
├── build.sh                   # 编译入口脚本
├── README.md                  # 本文档
├── op_host                    # Host 侧实现
│   ├── CMakeLists.txt         # Host 侧库构建配置（aclnn / 原型 / Tiling 库）
│   ├── add_custom.cpp         # 算子原型注册、Shape/数据类型推导、Tiling 实现
│   └── add_custom_tiling.h    # Tiling 数据结构定义（Host / Kernel 共享）
├── op_kernel                  # Kernel 侧实现
│   ├── CMakeLists.txt         # 核函数库构建配置
│   └── add_custom.cpp         # 核函数实现（GM->UB 搬运、Vector Add、UB->GM 写出）
└── scripts                    # 辅助脚本与验证脚本
    ├── env_check.sh           # 环境检查（CANN / 昇腾卡 / cmake）
    ├── test_add_custom.py     # 算子功能验证脚本
    └── clean.sh               # 清理编译产物
```

## 3. 适用环境

| 项目 | 要求 |
| --- | --- |
| 操作系统 | Linux（EulerOS / openEuler / Ubuntu 等） |
| 硬件 | 昇腾 AI 处理器（如 Atlas 800I/800T A2、Atlas 300I Duo 等 A2 系列） |
| CANN | CANN 8.0 及以上（含 Ascend C 自定义算子开发能力） |
| 软件 | CANN toolkit（`set_env.sh`、ASC CMake modules、cmake ≥ 3.19）、Python 3（验证脚本，需 numpy，NPU 验证另需 torch / torch_npu） |

## 4. 编译

### 4.1 环境准备

```bash
# 加载 CANN 环境（路径按实际安装位置替换）
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
```

### 4.2 配置构建目标

默认目标为 `ascend910b`。若使用其他芯片，需**同时**修改以下两处保持一致：

1. 根目录 `CMakeLists.txt` 中的 `ASCEND_SOC_SERIES`（或用 `cmake -DASCEND_SOC_SERIES=<系列>` 覆盖）；
2. `op_host/add_custom.cpp` 中 `AddConfig("<系列>")` 的取值。

### 4.3 执行编译

```bash
cd add_custom
./build.sh            # 默认目标 ascend910b
# 或
./build.sh <系列>     # 指定 AI 处理器系列
```

编译产物生成于 `build/` 目录（含可部署的算子 run 包）。可用 `bash scripts/env_check.sh` 预先检查环境。

## 5. 验证

```bash
python scripts/test_add_custom.py
```

脚本流程：生成随机 2 维 float16 输入 `x`、`y`（示例规模 `[64, 128]`）→ 在 NPU 上运行 `add_custom` → 与 CPU（numpy）参考结果在 float16 容差下比对，输出 `[PASS]` / `[FAIL]` 及最大绝对误差。

说明：

- 验证脚本以 `torch_npu` 为示例封装算子调用（`run_on_npu()`）；如使用其他框架集成方式，仅需替换该函数。
- 在无卡 / 无框架环境下运行会打印参考结果并跳过 NPU 比对，不影响交付。

## 6. 清理

```bash
bash scripts/clean.sh   # 删除 build/ 编译产物
```

## 7. 注意事项

- 交付目录中不包含任何 Git 文件、编译产物、缓存或日志；编译生成的 `build/` 目录请在提交前用 `clean.sh` 清理。
- Kernel 侧通过相对路径引用 `op_host/add_custom_tiling.h`（`#include "../op_host/add_custom_tiling.h"`），请保持两个目录的相对位置不变。
- Tiling 结构体字段在 Host 与 Kernel 两侧必须一致，修改 `add_custom_tiling.h` 时请同步检查两侧使用处。
- `op_host/add_custom.cpp` 中 `NUM_BLOCKS`（默认 8）决定 AI Core 数量，可按目标芯片核数调整；Kernel 侧自适应任意核数。

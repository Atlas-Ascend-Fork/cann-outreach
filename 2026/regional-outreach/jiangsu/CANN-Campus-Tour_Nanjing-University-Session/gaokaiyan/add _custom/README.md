# add_custom 自定义算子工程

基于 **Ascend C** 开发的自定义算子 `add_custom`：对两个输入张量 `x`、`y` 执行**逐元素加法**，输出结果张量 `z`，数学公式为：

```
z = x + y
```

## 1. 算子功能

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom` |
| 计算 | 逐元素加法 `z = x + y` |
| 输入 | `x`、`y`：形状一致，2 维 `[N2, N1]`，`float16`，数据格式 `ND` |
| 输出 | `z`：与 `x` 同形同型，2 维 `[N2, N1]`，`float16`，数据格式 `ND` |
| 计算平台 | 达昇（Ascend）AI Core 向量单元 |
| 实现方式 | Host 侧完成 Shape/类型推断与 Tiling 分块；Kernel 侧采用「双缓冲 + 向量管线（`CopyIn` / `Add` / `CopyOut`）」分块处理，避免 UB 溢出 |

### Tiling 切分规则

设总元素数 `total = N2 * N1`，满块大小 `kMaxBlockDim = 4096`（float16 元素）：

```
blockDim     = min(kMaxBlockDim, total)
blockNum     = ceil(total / blockDim)
tailBlockDim = total - (blockNum - 1) * blockDim
```

Kernel 侧按 `blockNum` 分块：前 `blockNum - 1` 块每块处理 `blockDim` 个元素，最后一块处理 `tailBlockDim` 个元素，块之间互不遗漏、互不重叠。

## 2. 适用环境

| 项目 | 要求 |
| --- | --- |
| 操作系统 | Linux（x86_64 或 aarch64）；Ascend C / CANN 工具链仅在 Linux 上运行 |
| CANN | 8.x（含 Ascend C 编译器 `ccec`）；如 8.0.RCx / 8.1.RCx |
| 芯片 | Ascend 310P / 910B 系列（AI Core 向量算子，`ND` 格式） |
| 依赖工具 | `cmake`（≥ 3.13）、`g++`（C++17）、`python3`（验证脚本） |
| 可选依赖 | `torch` + `torch_npu` + `numpy`（NPU 端到端验证） |

> 环境检查：`bash scripts/check_env.sh`

## 3. 工程结构

```
add_custom/
├── op_host/                        # Host 侧实现
│   ├── CMakeLists.txt              # Host 构建配置
│   ├── add_custom.json             # 算子原型定义（OpDef）
│   ├── include/
│   │   ├── add_custom.h            # Host 接口声明（InferShape/InferDataType/Tiling）
│   │   └── add_custom_tiling.h     # Tiling 数据结构（Host/Kernel 共享）
│   ├── kernels/
│   │   └── add_custom.json         # Kernel 注册
│   └── src/
│       └── add_custom.cpp          # Host 实现 + 算子注册
├── op_kernel/                      # Kernel 侧实现
│   ├── CMakeLists.txt              # Kernel 构建配置（ccec）
│   └── add_custom_kernel.cpp       # Ascend C 内核实现
├── scripts/                        # 辅助 / 验证脚本
│   ├── test_add_custom.py          # 验证脚本（逻辑自检 + NPU 端到端）
│   └── check_env.sh                # 环境检查脚本
├── build.sh                        # 构建入口
├── CMakeLists.txt                  # 顶层 CMake 配置
└── README.md                       # 本文件
```

## 4. 编译命令

在已安装 CANN 的 Linux 环境中（本工程为纯源码交付，未包含任何构建产物）：

```bash
# 1) 加载 CANN 环境（路径随安装位置而异）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2) 进入工程根目录
cd add_custom

# 3) 构建并打包（产出 build/pkg/）
bash build.sh

# 4) 安装到 CANN（使算子可用）
sudo cp -r build/pkg/* ${ASCEND_HOME_PATH}/opp/
```

清理构建产物：

```bash
bash build.sh clean
```

> 说明：`op_host/CMakeLists.txt` 中的 CANN 头文件/库路径、`op_kernel/CMakeLists.txt` 中的 `ccec` 路径与编译选项为 8.x 常见布局；不同 CANN 版本或 SoC 请按实际 SDK 调整。

## 5. 验证方法

验证脚本统一位于 `scripts/`：

```bash
# (可选) 先检查环境
bash scripts/check_env.sh

# 方式 A：纯逻辑自检 —— 无需 NPU / CANN，任何 Linux 环境可运行
#   校验 Tiling 切分算法（blockNum/blockDim/tail 覆盖完整、参数合法）
#   以及 float16 逐元素加法的参考结果
python3 scripts/test_add_custom.py --logic

# 方式 B：NPU 端到端 —— 需 CANN 环境 + 已构建安装的 add_custom 算子
#   在 ascend 设备上用 float16 [128, 256] ND 张量运行 z = x + y，
#   与 CPU 参考结果逐元素比较（float16 容差 rtol=1e-2, atol=1e-2）
python3 scripts/test_add_custom.py --npu

# 方式 C：全部可运行项（默认）
python3 scripts/test_add_custom.py
```

验证通过标准：

- 逻辑自检：Tiling 切分在所有用例下「无遗漏、无重叠、参数合法」，参考加法与 `x + y` 一致；
- NPU 端到端：`torch.allclose(z, x + y, rtol=1e-2, atol=1e-2)` 为 `True`。

> 若 NPU 端到端显示 `SKIP`，表示当前环境缺少 `torch_npu` 或算子尚未构建安装，请按脚本中的提示补齐；脚本不会把 `SKIP` 判为失败。

## 6. 其他说明

- 本工程只交付源码与构建配置，不含 `.git/`、缓存、编译产物、日志或压缩包；请勿在交付目录执行 `git init`。
- `scripts/test_add_custom.py` 中的 `tiling_split` 与 `op_host/src/add_custom.cpp` 的 `AddCustomImpl::Tiling` 切分算法保持一致，修改任一侧时请同步另一侧。

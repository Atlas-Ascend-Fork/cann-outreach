# add_custom 自定义算子工程

基于 **Ascend C** 编程语言实现的自定义算子工程。算子 `add_custom` 对两个输入张量 `x`、`y` 执行**逐元素加法**，返回结果张量 `z`。

## 1. 算子功能

- **算子名称**：`add_custom`
- **数学公式**：`z = x + y`（逐元素加法）
- **输入**：
  - `x`：张量，`float16`，2 维 `[N2, N1]`，ND 格式
  - `y`：张量，`float16`，2 维 `[N2, N1]`，ND 格式（与 `x` 同形状）
- **输出**：
  - `z`：张量，`float16`，2 维 `[N2, N1]`，ND 格式
- **实现要点**：
  - 逐元素加法各元素相互独立，Host 侧 tiling 将 2 维张量展平为一维，仅传递总元素数 `totalSize = N2 * N1`；
  - Kernel 侧依据 `GetBlockDim()` / `GetBlockIdx()` 将 `totalSize` 均匀划分到各 AI Core，每个 Core 负责连续区间 `[coreStart, coreEnd)`；
  - 每个 Core 在负责区间内按固定块大小（`MAX_BLOCK_SIZE = 32768` 元素）循环：`DataCopy` 搬运输入 `x/y` → 向量 `Add` 计算 → `DataCopy` 写回 `z`。

## 2. 适用环境

| 项目 | 要求 |
| --- | --- |
| 硬件 | Ascend AI 处理器（如 Ascend 910B / 310P，芯片型号可通过环境变量 `ASCEND_SOC` 指定） |
| 驱动/固件 | 已安装并与芯片匹配的 NPU 驱动及固件 |
| CANN | 已安装 CANN（ascend-toolkit），并执行 `source <CANN安装路径>/set_env.sh` 使 `ASCEND_HOME_PATH` 生效 |
| Python | Python 3.x |
| PyTorch | 已安装 NPU 版 PyTorch（`torch_npu`），可调用 `torch.utils.cmake_prefix_path` |
| 编译器 | CMake ≥ 3.10.2、C++17 编译器（gcc 或 clang） |

## 3. 工程目录结构

```
add_custom/
├── build.sh                 # 构建入口脚本
├── CMakeLists.txt           # 构建配置（根）
├── README.md                # 本文档
├── op_host/                 # Host 侧实现
│   ├── CMakeLists.txt
│   ├── op_def/              # 算子定义
│   │   ├── CMakeLists.txt
│   │   └── add_custom.tde   # 算子定义文件（TDE）
│   ├── op_graph/            # 图侧解析器
│   │   ├── CMakeLists.txt
│   │   └── add_custom.cpp   # shape / data type 推断
│   ├── tiling/              # tiling 参数计算
│   │   ├── CMakeLists.txt
│   │   └── tiling_api/
│   │       ├── CMakeLists.txt
│   │       ├── add_custom_tiling.h
│   │       └── add_custom_tiling.cpp
│   └── op_api/              # torch 扩展入口
│       ├── CMakeLists.txt
│       ├── add_custom.h
│       └── add_custom.cpp
├── op_kernel/               # Kernel 侧实现
│   ├── CMakeLists.txt
│   └── add_custom.cpp       # AscendC 算子内核
└── scripts/                 # 辅助脚本 / 验证脚本
    ├── run_test.py          # 验证脚本（Python）
    └── run_test.sh          # 验证脚本（shell 封装）
```

## 4. 编译命令

在工程根目录（`add_custom/`）下执行：

```bash
# 1) 确认 CANN 环境已加载（使 ASCEND_HOME_PATH 生效）
source /usr/local/Ascend/ascend-toolkit/set_env.sh   # 路径按实际安装位置修改

# 2) 按需指定芯片型号（默认 Ascend910B）
export ASCEND_SOC=Ascend910B

# 3) 一键构建
bash build.sh
```

`build.sh` 的构建流程：
1. 检查环境变量（`ASCEND_HOME_PATH`、PyTorch）；
2. 调用 `tde_compiler.py` 编译算子定义 `op_host/op_def/add_custom.tde` 生成 op_def proto；
3. 调用 `npu-compile` 将 AscendC 内核 `op_kernel/add_custom.cpp` 编译为 `.o`；
4. 通过 `cmake` + `make` 编译 Host 侧（`op_graph` / `tiling` / `op_api`）；
5. 打包生成算子 `.so`（输出于 `build/` 目录，如 `build/libadd_custom.so`）。

> 说明：`tde_compiler.py` 与 `npu-compile` 的具体路径及参数随 CANN 版本略有差异，`build.sh` 中已给出通用路径并带有缺失提示，如环境不一致请按实际版本微调。

## 5. 验证方法

验证脚本统一位于 `scripts/` 目录，不另建 `test/` 或 `tests/`。

方式一（推荐，shell 封装）：

```bash
bash scripts/run_test.sh
# 或指定 .so 路径与 shape
bash scripts/run_test.sh build/libadd_custom.so 256,256
```

方式二（直接调用 Python 脚本）：

```bash
python3 scripts/run_test.py \
    --op_path build/libadd_custom.so \
    --shape 256,256 \
    --seed 0
```

验证逻辑：
1. 在 NPU 上随机生成两个 `float16`、2 维 `[N2, N1]` 的输入张量 `x`、`y`；
2. 通过 `torch.ops.add_custom.add_custom(x, y)` 调用本算子得到 `z`；
3. 与 PyTorch 参考实现 `x + y` 对比，使用 `torch.allclose`（`rtol=1e-2, atol=1e-2`）判定；
4. 校验输出的 shape、dtype 与数值，打印最大/平均绝对误差；
5. 退出码 `0` 表示验证通过（`[PASS]`），`1` 表示失败（`[FAIL]`）。

## 6. Python 侧调用示例

```python
import torch

# 加载算子
torch.ops.load_library("build/libadd_custom.so")

# 构造输入 (float16, 2 维, NPU)
x = torch.randn(256, 256, dtype=torch.float16).to("npu")
y = torch.randn(256, 256, dtype=torch.float16).to("npu")

# 调用算子
z = torch.ops.add_custom.add_custom(x, y)
```

## 7. 注意事项

- 本算子当前仅支持 **float16**、**2 维 [N2, N1]**、**ND 格式**，输入 `x`、`y` 形状必须一致；如需扩展其它 dtype / 维度 / 格式，请同步修改 `op_def/add_custom.tde`、`op_graph`、`tiling` 与 `op_api` 中的校验与逻辑。
- 工程根目录仅包含 `op_host/`、`op_kernel/`、`scripts/`、`build.sh`、`CMakeLists.txt`、`README.md` 六项；不含任何 Git 文件或元数据、缓存、编译产物、日志、压缩包或无关文件。
- 本仓库不执行 `git init`；如需纳入版本管理，请由使用者自行处理。

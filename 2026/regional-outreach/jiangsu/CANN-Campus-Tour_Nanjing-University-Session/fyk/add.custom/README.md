# add_custom 算子

## 1. 算子功能

`add_custom` 是一个使用 **Ascend C** 编程语言实现的自定义算子，对两个输入张量
`x`、`y` 执行**逐元素加法**，返回结果张量 `z`：

```
z = x + y
```

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom` |
| 数学公式 | `z = x + y`（逐元素） |
| 输入 | `x`、`y` |
| 输出 | `z` |
| 张量形状 | 2 维 `[N2, N1]`（两个维度均支持动态） |
| 数据类型 | `float16` |
| 数据格式 | `ND` |
| 计算后端 | AI Core（Ascend C / AICPU 路径） |
| 运算特性 | 逐元素，`x`、`y`、`z` 形状与 dtype 保持一致 |

## 2. 适用环境

| 环境项 | 要求 |
| --- | --- |
| 操作系统 | 主流 Linux 发行版（CentOS / Ubuntu 等） |
| 硬件 | 昇腾 AI 处理器（Ascend 910 / 310 系列） |
| 驱动 & 固件 | 已正确安装 `Ascend-HD` 驱动及固件 |
| CANN 工具包 | 建议 CANN 8.x（`ascend-toolkit`），已 `source set_env.sh` |
| 编译器 | CANN 自带 bisheng 工具链（编译 Ascend C） |
| 验证依赖 | `python3`、`torch`、`torch_npu` |

> 不同 CANN 版本中 `ascend-toolkit` 内部路径（include / lib64 / bisheng）
> 可能略有差异。工程内 `CMakeLists.txt` 以 `latest/x86_64-linux` 为默认路径，
> 如本机路径不同，请相应调整 `op_kernel/CMakeLists.txt` 与
> `op_host/CMakeLists.txt` 中的 `ASCEND_HOME_PATH` 子路径。

## 3. 工程结构

工程根目录仅包含以下 6 项：

```
add_custom/
├── CMakeLists.txt              # 顶层构建配置（构建入口配置）
├── build.sh                    # 构建入口脚本
├── README.md                   # 本说明文档
├── op_host/                    # Host 侧实现
│   ├── CMakeLists.txt
│   ├── op_def/
│   │   └── add_custom.tde.def  # 算子定义（文本定义 .tde.def）
│   └── op_tiling/
│       ├── CMakeLists.txt
│       ├── add_custom_tiling.h  # tiling 公共头（Host/Kernel 共享）
│       └── add_custom_tiling.cpp
├── op_kernel/                  # Kernel 侧实现（Ascend C）
│   ├── CMakeLists.txt
│   └── add_custom.cpp
└── scripts/                    # 辅助 & 验证脚本
    ├── setup_env.sh            # 加载 CANN 环境
    └── test_add_custom.py      # NPU 正确性验证脚本
```

### 各部分职责

- **`op_host/op_def/add_custom.tde.def`**：算子的文本定义，声明输入输出、
  形状、dtype、格式及后端。
- **`op_host/op_tiling/`**：Host 侧 tiling。读取输入形状、计算总元素数，
  并把数据切分为若干 block（`blockDim` / `blockNum` / `tailDim`），
  写入 `AddCustomTilingData` 供 Kernel 读取。
- **`op_kernel/add_custom.cpp`**：Ascend C Kernel。按 tiling 切分的 block
  循环，对每个 block 执行 `GM -> L1 -> 向量加法 -> GM` 的数据搬运与计算。
- **`scripts/`**：环境加载与正确性验证脚本（测试统一放在此处，不另建
  `test/` / `tests/`）。

## 4. 编译命令

```bash
# 1) 加载 CANN 环境（注入 ASCEND_HOME_PATH 等）
source scripts/setup_env.sh
#   或手动: source <cann_install_dir>/set_env.sh

# 2) 构建算子
bash build.sh
```

`build.sh` 会自动：加载 CANN 环境 → 创建 `build/` → `cmake` 配置 →
`make` 编译。编译产物位于 `build/` 目录：

```
build/
└── op_host/
    ├── op_proto/               # 解析后的算子定义 (json)
    ├── lib64/                  # tiling 动态库 (libadd_custom_tiling.so)
    └── ...
```

构建完成后，可将算子安装到 CANN 算子库目录（按需调整路径）：

```bash
cp -r build/op_host "${ASCEND_HOME_PATH}/opp/"
```

> 说明：交付目录本身不含 `build/`；`build/` 仅由 `build.sh` 运行时生成，
> 便于在干净环境重新构建。

## 5. 验证方法

正确性验证脚本位于 `scripts/test_add_custom.py`（统一放在 `scripts/`，
不另建 `test/` / `tests/`）。

```bash
# 1) 加载 CANN 环境
source scripts/setup_env.sh

# 2) 先做环境自检（不真正调用算子，仅验证 NPU / 参考逻辑可用）
python scripts/test_add_custom.py --ref-only

# 3) 运行完整验证（多组 2 维形状）
python scripts/test_add_custom.py

# 可选：指定设备与形状
python scripts/test_add_custom.py --device 0 --shapes "[2,16],[32,32],[128,256]"
```

脚本逻辑：
1. 初始化 NPU 设备（`torch_npu`）；
2. 对每组 2 维形状构造 `float16` 输入 `x`、`y`；
3. 调用 `add_custom` 得到 `z`（调用入口封装在脚本的 `call_add_custom()`，
   请按实际算子注册/接入方式调整该函数）；
4. 用 `float32` 计算 CPU 参考结果，比较 `z` 与参考：
   输出 `max_abs_err`、`rel_err`，并以 `torch.allclose`（`atol=1e-2, rtol=1e-2`）
   判定；
5. 全部通过则打印 `RESULT: PASS`，否则 `RESULT: FAIL`。

## 6. 使用示例（接入后）

算子安装到 CANN 后，可在图/推理引擎中按算子名 `AddCustom` 调用，
输入两个 2 维 `float16` ND 张量，输出同形状 `float16` 张量：

```python
import torch
import torch_npu

device = "npu:0"
torch_npu.npu.set_device(device)

x = torch.randn(128, 256, dtype=torch.float16, device=device)
y = torch.randn(128, 256, dtype=torch.float16, device=device)
z = torch.ops.add_custom.add_custom(x, y)   # 按实际注册方式调用
```

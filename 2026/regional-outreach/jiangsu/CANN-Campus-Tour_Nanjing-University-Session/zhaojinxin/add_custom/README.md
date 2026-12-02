# add_custom 算子工程

基于 **Ascend C**（昇腾 C）编程语言实现的自定义算子 **add_custom**，对两个输入张量 `x`、`y` 执行逐元素加法，输出结果张量 `z`。

## 1. 算子功能

- **算子名称**：`add_custom`
- **计算公式**：`z = x + y`（逐元素加法）
- **输入**：
  | 参数 | 说明 | Shape | 数据类型 | 数据格式 |
  | --- | --- | --- | --- | --- |
  | `x` | 输入张量 1 | `[N2, N1]`（2 维） | `float16` | `ND` |
  | `y` | 输入张量 2（与 `x` 同形） | `[N2, N1]`（2 维） | `float16` | `ND` |
- **输出**：
  | 参数 | 说明 | Shape | 数据类型 | 数据格式 |
  | --- | --- | --- | --- | --- |
  | `z` | 结果张量 | `[N2, N1]`（2 维） | `float16` | `ND` |

**Kernel 实现要点**（`op_kernel/add_custom.cc`）：采用 Ascend C 向量接口，单 AI Core 按 `vectorTileSize`（4096 个元素）分块处理，数据流为 `GM(x,y) →(CopyIn)→ UB(x,y) →(Add)→ UB(z) →(CopyOut)→ GM(z)`；Tiling 参数（元素总数、分块大小）由 Host 侧 tiling 函数计算后经框架传入 Kernel。

## 2. 适用环境

| 项目 | 要求 |
| --- | --- |
| 目标平台 | 昇腾 Ascend AI Processor（CANN 8.x 系列，支持 Ascend C 算子开发） |
| CANN 版本 | CANN 8.x（已安装 `ascend-toolkit`） |
| 数据类型 | `float16` |
| 数据格式 | `ND` |
| 张量维度 | 2 维 `[N2, N1]` |
| 操作系统 | Linux（CANN 官方支持环境） |
| 构建依赖 | CMake ≥ 3.10、g++（Host 侧 tiling）、Ascend C 设备编译器（Kernel 侧，随 CANN 提供） |

## 3. 工程结构

```
add_custom/
├── build.sh                    # 构建入口脚本
├── CMakeLists.txt              # 顶层 CMake 构建配置
├── README.md                   # 本说明文档
├── op_host/                    # Host 侧实现
│   ├── CMakeLists.txt          # tiling 插件构建配置
│   ├── add_custom_tiling.h     # Tiling 数据结构（Host/Kernel 共享）
│   ├── add_custom_tiling.cc    # Tiling 函数实现（AddCustomTilingFunc）
│   └── op_def/
│       └── add_custom.json     # 算子定义（op_def）
├── op_kernel/                  # Kernel 侧实现（Ascend C）
│   ├── CMakeLists.txt          # Kernel 交叉编译配置（Ascend C 编译器）
│   └── add_custom.cc           # 算子 Kernel 实现（z = x + y）
└── scripts/                    # 辅助 / 验证脚本
    ├── test_add_custom.py      # 功能验证脚本（torch_npu）
    └── test_add_custom.sh      # 验证运行入口
```

## 4. 编译命令

**1. 加载 CANN 环境**（按实际安装路径调整）：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

**2. 执行构建**（项目根目录下）：

```bash
cd add_custom
./build.sh
```

构建完成后，算子被打包为标准算子包：

```
op_package/
└── op/
    ├── op_def/
    │   └── add_custom.json        # 算子定义
    ├── op_host/
    │   └── libtiling_add_custom.so  # Host 侧 tiling 插件
    └── op_kernel/
        └── add_custom.so            # 设备侧 Kernel
```

> 如需手动分步构建：
> ```bash
> cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
> cmake --build build -j
> ```

## 5. 验证方法

**1. 使算子生效**（指向构建生成的算子包）：

```bash
cd add_custom
export ASCEND_CUSTOM_OPP_PATH=$(pwd)/op_package
```

**2. 运行功能验证脚本**：

```bash
./scripts/test_add_custom.sh
```

脚本会在 NPU 上构造多组随机 `float16` 二维张量 `x`、`y`（如 `[1,128]`、`[4,1024]` 等），调用 `add_custom` 计算 `z`，并与参考结果 `x + y`（fp32 计算后转回 fp16）比对，容差 `atol = rtol = 1e-2`。全部用例通过时输出：

```
==> All add_custom tests PASSED
```

**3. 等价的交互式验证**（可选）：

```python
import torch
import torch_npu

torch.npu.set_device(0)
x = torch.randn(4, 1024, dtype=torch.float16, device="npu")
y = torch.randn(4, 1024, dtype=torch.float16, device="npu")
z = torch_npu.npu_add_custom(x, y)          # 调用自定义算子
assert torch.allclose(z, x + y, atol=1e-2, rtol=1e-2)
```

## 6. 备注

- 交付目录仅包含 `op_host/`、`op_kernel/`、`scripts/`、`build.sh`、`CMakeLists.txt`、`README.md` 六项；不含 Git 元数据（`.git/`、`.gitignore` 等）、缓存、编译产物、日志或压缩包。`build/` 与 `op_package/` 仅在运行 `./build.sh` 后于本机生成，不属于交付内容。
- 若你的 CANN 小版本中 Ascend C 设备编译器路径或 Host 侧链接库名称与 `op_kernel/CMakeLists.txt`、`op_host/CMakeLists.txt` 中的默认值不同，编译报错时请按本机 `ascend-toolkit` 实际路径微调这两处即可，工程其余部分无需改动。

# add_custom 自定义算子

基于 Ascend C 的自定义算子工程，实现两个输入张量的逐元素加法。

## 1. 算子功能

- **算子名称**：`add_custom`
- **数学公式**：`z = x + y`（逐元素加法）

| 参数 | 方向 | 数据类型 | Shape | 数据格式 | 说明 |
| ---- | ---- | -------- | ----- | -------- | ---- |
| x | 输入 | float16 | 2 维，[N2, N1] | ND | 输入张量 |
| y | 输入 | float16 | 2 维，[N2, N1] | ND | 输入张量，shape 必须与 x 一致（不支持广播） |
| z | 输出 | float16 | 2 维，[N2, N1] | ND | 输出张量，shape 与数据类型与 x 相同 |

约束：

- x、y、z 均为 2 维 ND 格式 float16 张量，各维大小 ≥ 1；
- 按行优先顺序将 2D 张量展平为一维处理（ND 格式下即连续内存）；
- 任意 [N2, N1] 形状均支持（非对齐尾部由 Kernel 侧逐元素标量处理兜底）。

## 2. 工程结构

工程根目录仅包含 `op_host/`、`op_kernel/`、`scripts/`、`build.sh`、`CMakeLists.txt`、`README.md` 六项。

```
add_custom/
├── build.sh                  # 构建入口脚本
├── CMakeLists.txt            # 构建配置（Host 库 + Kernel 库）
├── README.md                 # 本说明文档
├── op_host/                  # Host 侧实现
│   ├── inc/
│   │   ├── add_custom.h      # Host 侧公共声明（Tiling 函数声明）
│   │   └── add_custom_tiling.h  # Tiling 结构体定义（Host/Kernel 共用）
│   └── src/
│       ├── add_custom.cpp    # 算子原型注册、形状/数据类型推断
│       └── add_custom_tiling.cpp  # Tiling 实现
├── op_kernel/                # Kernel 侧实现
│   └── add_custom.cpp        # Ascend C 核函数（搬入-计算-搬出流水）
└── scripts/                  # 辅助脚本及验证脚本
    ├── gen_tiling.py         # Tiling 参数生成与切分校验工具（纯 Python）
    └── verify.sh             # 一键验证脚本（文件检查 + 构建 + Tiling 校验）
```

## 3. 实现原理

1. **Host 侧（Tiling）**：`AddCustomTilingFunc` 计算输入张量总元素个数 `totalLength = N2 * N1` 并写入 `AddCustomTilingData`，同时通过 `SetSimdNumBlocks(NUM_BLOCKS)` 指定参与计算的 SIMD 核数量（默认 8）。
2. **多核切分（Kernel 入口）**：每个 AI Core 依据 `GetBlockIdx()/GetBlockNum()` 均分数据。总量先对齐到 32 字节再均分，每核长度再对齐到 32 字节（FP16 下即 16 个元素），保证各核起始偏移满足 `DataCopy` 的 32B 对齐约束。
3. **核内切块**：每核数据按 `TILE_LENGTH = 16384` 个元素（32KB）切块，沿 GM → UB（`DataCopy` 搬入）→ Vector 计算（`Add`）→ UB → GM（`DataCopy` 搬出）的流水执行。
4. **尾部处理**：某核数据尾部不足 16 个元素（32B）时，`DataCopy` 会向下取整丢数据，故改用 `GlobalTensor::GetValue/SetValue` 逐元素标量计算兜底。

## 4. 适用环境

| 项目 | 要求 |
| ---- | ---- |
| 硬件 | Atlas A2 系列训练/推理产品（以 Ascend 910B 为例）；A3 等其他系列请修改 `AddConfig` 与 `ASCEND_SOC_SERIES` |
| CANN | CANN 8.0.RCx（Ascend C / 自定义算子开发流程） |
| 操作系统 | 与 CANN 包一致的 Linux 发行版（如 Ubuntu 20.04 / 22.04） |
| 编译器 | CANN 套件提供的 g++（支持 `-x Ascend` 编译 Ascend C） |
| 构建工具 | CMake ≥ 3.13.4 |
| 辅助工具 | Python 3（仅用于 `scripts/` 中的验证脚本，非构建依赖） |

环境初始化（按 CANN 版本路径调整）：

```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.bash
```

## 5. 编译

方式一（推荐，构建入口）：

```bash
cd add_custom
chmod +x build.sh
./build.sh                # 使用环境变量或默认 CANN 路径
# ./build.sh -p /path/to/ascend-toolkit/latest   # 显式指定 CANN 路径
# ./build.sh -c                # 清理后重新构建
```

方式二（手动 CMake）：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
cmake --build build -j
```

构建产物位于 `build/output/`：

| 产物 | 说明 |
| ---- | ---- |
| `libadd_custom_host.so` | Host 侧算子库（算子原型注册 + Tiling），部署至 CANN 算子插件目录 |
| `libadd_custom_kernel.so` | Kernel 侧算子库（Ascend C 编译产物） |

> 注：`build/` 目录为构建产物，不属于交付内容；不同 CANN 版本的依赖库名可能略有差异，如链接报错请按实际 `lib64` 目录内容微调 `CMakeLists.txt` 中的 `target_link_libraries`。

## 6. 部署

按 CANN《自定义算子开发》文档的算子部署流程操作（概要）：

1. 将 `libadd_custom_host.so` 部署至 CANN 自定义算子插件目录（如 `opp/vendors/customize/` 下对应版本目录）；
2. 执行该目录下的 `set_env.bash` 完成算子环境注册；
3. 即可通过构图框架（PyTorch + torch_npu 等）调用 `add_custom` 算子。

## 7. 验证方法

### 7.1 一键验证（开发机可离线执行）

```bash
cd add_custom
bash scripts/verify.sh              # 或 bash scripts/verify.sh <cann路径>
```

`verify.sh` 依次执行三层验证：

1. **工程文件完整性检查**：关键源文件是否齐全；
2. **构建验证**：调用 `build.sh` 完整构建，检查 `libadd_custom_host.so` / `libadd_custom_kernel.so` 是否生成；
3. **Tiling 逻辑验证**：对多组 shape（含非对齐尾部、小尺寸边界）运行 `scripts/gen_tiling.py`，校验多核切分的元素覆盖完整性与 32B 对齐。

单独运行 Tiling 校验工具：

```bash
python3 scripts/gen_tiling.py --shape 8,4096     # 或 --n2 8 --n1 4096 [--blocks 8]
```

### 7.2 真机精度验证（需 NPU 设备 + 算子已部署）

以 torch_npu 为例（算子安装后的调用名以实际注册为准）：

```python
import torch
import torch_npu

x = torch.randn(8, 4096, dtype=torch.float16).npu()
y = torch.randn(8, 4096, dtype=torch.float16).npu()

# 调用 add_custom 算子
z = torch_npu.npu_add_custom(x, y)

# 与 CPU 参考结果比对
ref = (x.cpu().float() + y.cpu().float())
assert torch.allclose(z.cpu().float(), ref, atol=1e-2, rtol=1e-2)
print("add_custom on-device test PASSED")
```

建议覆盖的测试 shape：`[8, 4096]`（常规对齐）、`[3, 5000]`（尾部非对齐）、`[1, 16]` / `[5, 15]`（小尺寸边界）。

## 8. 注意事项

- 目标处理器系列需在两处保持一致：`op_host/src/add_custom.cpp` 中的 `.AddConfig("ascend910b")` 与 `CMakeLists.txt` 中的 `ASCEND_SOC_SERIES`；
- Host 侧核数 `NUM_BLOCKS`（`op_host/src/add_custom_tiling.cpp`）与 `scripts/gen_tiling.py` 中的 `NUM_BLOCKS_DEFAULT` 需保持一致；
- Kernel 中 `TILE_LENGTH`、`ALIGN_ELEM` 与 `scripts/gen_tiling.py` 中的对应常量需保持一致；
- 本算子仅支持 float16，如需扩展 FP32 等其他类型，需同步修改算子原型 `DataType`、Kernel 数据类型及对齐常量（FP32 下 32B 对齐对应 8 个元素）。

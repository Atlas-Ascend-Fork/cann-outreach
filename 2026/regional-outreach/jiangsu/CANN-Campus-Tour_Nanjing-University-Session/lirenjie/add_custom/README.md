# add_custom 算子工程

## 1. 算子功能

`add_custom` 是一个 Ascend C 自定义算子，对两个输入张量 `x`、`y` 执行逐元素加法，输出结果张量 `z`：

```
z = x + y
```

| 属性 | 说明 |
| --- | --- |
| 算子名称 | `add_custom` |
| 输入 | `x`: float16 张量；`y`: float16 张量 |
| 输出 | `z`: float16 张量 |
| Shape | 2 维 `[N2, N1]`（如 `[64, 128]`），`x`、`y`、`z` 形状一致 |
| 数据类型 | float16 (half) |
| 数据格式 | ND |
| 对齐约束 | 总元素数 `N2 * N1` 须为 16 的整数倍（32 字节逐元素拷贝对齐要求） |

Kernel 侧实现方式：将张量一维展平后按块划分（单块 8192 个元素，16KB），各 AI Core 隔块轮转处理；单块数据流为 `GM -> L1 -> UB（向量加法）-> L1 -> GM`。

## 2. 适用环境

| 项目 | 要求 |
| --- | --- |
| 操作系统 | 麒麟 V10 / Ubuntu 20.04+ / CentOS 7.6+（CANN 支持的主流 Linux） |
| CANN 版本 | CANN 8.x（含 Ascend C 编程接口与 bisheng 工具链） |
| AI 处理器 | Atlas 300I Duo / 300V / 800I 等（默认按 `ascend910b` 编译，可用 `-h` 指定 `ascend310p3` 等） |
| 工具链 | CMake ≥ 3.13.4、G++、bisheng-c（随 CANN toolkit 提供） |
| 测试环境（可选） | Python 3.7+、torch 2.x、torch_npu（与 CANN 版本配套） |

## 3. 工程结构

```
add_custom/
├── build.sh                 # 构建入口
├── CMakeLists.txt           # 构建配置 (CMake)
├── README.md                # 本说明文档
├── op_host/                 # Host 侧实现
│   ├── add_custom_tiling.h      # Tiling 参数结构定义 (Host/Kernel 共用)
│   ├── add_custom_tiling.cpp    # Host 侧 Tiling 参数计算实现
│   └── add_custom_def.csv       # 算子定义文件 (生成算子 proto 使用)
├── op_kernel/               # Kernel 侧实现
│   └── add_custom.cpp           # Ascend C kernel: z = x + y
└── scripts/                 # 辅助/测试脚本
    └── test_op.py               # 功能验证脚本 (torch_npu 调用 + CPU 参考比对)
```

## 4. 编译

```bash
# 1) 加载 CANN 环境 (路径按实际安装调整)
source /usr/local/Ascend/ascend-toolkit/latest/set_env.bash

# 2) 进入工程目录并构建
cd add_custom
./build.sh                    # 默认 ascend910b
./build.sh -h ascend310p3     # 或其他 AI 处理器型号
```

构建产物位于 `build/output/`：

| 产物 | 说明 |
| --- | --- |
| `add_custom.o` | kernel 目标文件（bisheng-c 编译） |
| `libadd_custom_tiling.so` | host 侧 tiling 库（含 `TilingAddCustom` 计算接口） |

> 说明：若使用完整的算子工具链（如 msopbuild 打包流程），可将 `build/output/` 中的产物连同 `op_host/add_custom_def.csv` 交给工具链集成进算子库。

## 5. 验证方法

### 5.1 功能测试（推荐）

```bash
# 确保 CANN 与 torch/torch_npu 环境已加载
source /usr/local/Ascend/ascend-toolkit/latest/set_env.bash

python scripts/test_op.py
```

脚本流程：在 NPU 上构造 `float16` 的 `x`、`y`（shape `[64, 128]`）→ 通过
`torch_npu.npu.build_custom_kernel` 注册本算子 → 调用 `torch_npu.npu.add_custom(x, y)`
得到 `z` → 与 CPU 端 `x + y` 参考结果比对。

预期输出（末行）：

```
[PASS] add_custom 测试通过: z = x + y 结果与参考实现一致
```

> 提示：若当前 torch_npu 的 eager 模式不支持自定义算子调度，可在脚本中启用图模式
> （`torch_npu.npu.set_compile_mode(jit_compile=False)` 后再执行前向）。

### 5.2 手工调用

注册算子后可按如下方式调用（等价于测试脚本中的核心步骤）：

```python
import torch
import torch_npu

torch_npu.npu.build_custom_kernel("add_custom", "/path/to/build/output/add_custom.o")

x = torch.randn(64, 128, dtype=torch.float16).npu()
y = torch.randn(64, 128, dtype=torch.float16).npu()
z = torch_npu.npu.add_custom(x, y)
assert torch.allclose(z.float().cpu(), (x.cpu().float() + y.cpu().float()), rtol=1e-2, atol=1e-2)
```

## 6. 注意事项

- 输入 shape 须满足 `N2 * N1 % 16 == 0`，否则 host 侧 tiling 计算接口返回失败。
- `build.sh` 的 `build/` 目录为编译产物目录，不属于工程交付内容。
- Kernel 中 `blockDim`（8192 元素/块）在 `op_host/add_custom_tiling.cpp` 中定义，
  如需调整块大小请保证其为 16 的整数倍且不超过 L1/UB 容量。

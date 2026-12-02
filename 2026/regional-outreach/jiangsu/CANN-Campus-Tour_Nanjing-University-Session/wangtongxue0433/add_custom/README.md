# add_custom 自定义算子（Ascend C）

## 1. 算子功能

`add_custom` 对两个输入张量 `x`、`y` 执行**逐元素加法**，输出结果张量 `z`：

```
z = x + y
```

| 张量 | 角色 | Shape | 数据类型 | 数据格式 |
| ---- | ---- | ----- | -------- | -------- |
| `x`  | 输入 | 2 维，如 [N2, N1] | float16 | ND |
| `y`  | 输入 | 2 维，与 `x` 相同 | float16 | ND |
| `z`  | 输出 | 2 维，与 `x` 相同 | float16 | ND |

实现要点：

- **Host 侧**（`op_host/`）：完成输出 Shape / 数据类型推断（逐元素运算，输出与输入 `x` 一致），以及 tiling 计算——将 2 维张量按总元素数 `N2 * N1` 划分为若干数据块（每块 `BLOCK_SIZE = 32768` 个元素，float16 下 64KB，满足 910 系列芯片 UB 容量），生成 `TilingData` 写入 GM 供 Kernel 读取。
- **Kernel 侧**（`op_kernel/`）：使用 Ascend C 的 `TPipe` / `TQue` 接口，以双缓冲流水方式逐块执行 `GM -> UB 加载 → 向量逐元素加法 → UB -> GM 存储`；末块按剩余元素数截断，避免越界。
- 2 维 ND 张量按行优先展平为 1 维元素序列处理，天然兼容任意 `[N2, N1]` 形状。

## 2. 适用环境

| 项目 | 要求 |
| ---- | ---- |
| 算子语言 | Ascend C |
| CANN 版本 | CANN 8.0.x（Ascend Toolkit 8.0 及以上） |
| 芯片 | Ascend910B（默认，构建时可用 `SOC` 环境变量调整，如 `Ascend910`） |
| 操作系统 | Linux（CANN 官方支持发行版） |
| 功能验证依赖（可选） | Python 3 + `torch` + `torch_npu`（仅 `scripts/verify.py` 的功能验证步骤需要） |

## 3. 工程目录结构

```
add_custom/
├── op_host/
│   ├── tiling_key.h              # tiling 数据结构 TilingData（Host/Kernel 共用）
│   ├── add_custom_tiling.cpp     # Host 侧：Shape/Dtype 推断 + tiling 计算
│   └── op_def/
│       └── add_custom.json       # 算子定义（opdef）
├── op_kernel/
│   └── add_custom.cpp            # Kernel 侧：Ascend C 内核实现
├── scripts/
│   └── verify.py                 # 验证脚本（tiling 逻辑验证 + 可选功能验证）
├── build.sh                      # 构建入口脚本
├── CMakeLists.txt                # 构建配置
└── README.md                     # 本文档
```

## 4. 编译命令

```bash
# 1. 加载 CANN 环境变量
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2. 进入工程根目录并构建
cd add_custom
./build.sh

# 指定芯片型号构建（可选）
SOC=Ascend910 ./build.sh
```

构建产物位于 `build/` 目录：

| 产物 | 说明 |
| ---- | ---- |
| `build/libadd_custom_tiling.so` | Host 侧 tiling 共享库 |
| `build/kernel/add_custom.o` | Kernel 侧 Ascend C 编译产物 |

## 5. 验证方法

```bash
# 一键验证（先 tiling 逻辑验证，再尝试功能验证）
python3 scripts/verify.py

# 仅执行 tiling 逻辑验证（无需 NPU 硬件）
python3 scripts/verify.py --tiling
```

验证内容：

1. **tiling 逻辑验证**（纯 Python，无需硬件）：复现 `TilingAddCustom` 的划分逻辑，校验数据块完整覆盖全部元素且无重叠、无遗漏，覆盖单块 / 恰好整块 / 跨块末块截断 / 大张量等场景。
2. **功能验证**（需 NPU 设备、已构建并加载的算子、`torch`/`torch_npu` 环境）：生成 `[8, 256]` 的 float16 随机输入，调用 `add_custom` 得到 `z`，与 PyTorch 参考实现 `x + y` 对比，要求 dtype 为 float16、shape 一致且最大误差不超过 `1e-2`；环境不满足时自动跳过。

> 注：功能验证中的算子调用路径（`torch.ops.add_custom.add_custom`）以算子实际注册到框架后的路径为准，如有差异请按注册信息调整 `scripts/verify.py` 中的调用。

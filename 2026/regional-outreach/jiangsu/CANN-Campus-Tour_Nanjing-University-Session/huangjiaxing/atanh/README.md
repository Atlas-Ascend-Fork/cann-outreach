# atanh 算子（AscendC 自定义算子）

`atanh` 是一个基于 **AscendC** 框架开发的自定义算子，用于对张量逐元素计算**双曲反正切**
（inverse hyperbolic tangent）。

## 1. 算子功能

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `atanh` |
| 框架 | AscendC（CANN 自定义算子） |
| 输入 | 1 个，`self`，float16，ND 格式 |
| 输出 | 1 个，`out`，float16，ND 格式 |
| 形状 | 4 维 `[N4, N3, N2, N1]`，输出形状与输入一致 |
| 计算 | `out[i] = atanh(self[i]) = 0.5 * ln((1 + self[i]) / (1 - self[i]))` |

- **定义域**：`|x| < 1`。`x = ±1` 时结果为无穷大，`|x| > 1` 时结果未定义（NaN）。
- **计算方式**：Kernel 侧使用 AscendC 向量数学库的 `Atanh` 算子逐元素计算；
  数据按固定大小的 block 在多个 AI Core 上交错分发，每个 block 从全局内存
  （GM）搬运到片上本地内存（UB/L1），计算后再搬回全局内存。

## 2. 工程结构

```
atanh/
├── op_host/            # Host 侧实现
│   ├── atanh.cpp           # 算子签名注册、形状推断（InferShape）、tiling 计算（InferTiling）
│   ├── atanh_tiling.h      # host / kernel 共享的 tiling 结构定义
│   ├── atanh_tiling.cpp    # host 侧 tiling 计算实现
│   └── CMakeLists.txt      # host 侧 .so 构建配置
├── op_kernel/          # Kernel 侧实现
│   ├── atanh_kernel.cpp    # AscendC 核函数实现（DataCopy + 向量 Atanh）
│   └── CMakeLists.txt      # AscendC 核编译配置
├── scripts/            # 辅助 / 验证脚本
│   ├── test_atanh.py       # 功能验证脚本（NumPy 参考实现 + 多组 4D 用例）
│   └── check_env.sh        # CANN 环境检查脚本
├── build.sh            # 构建入口
├── CMakeLists.txt      # 顶层构建配置
└── README.md           # 本说明文档
```

## 3. 适用环境

- **CANN（Ascend）工具包**：建议 8.x 及以上（如 `ascend-toolkit 8.0.RC1`+，
  需支持 AscendC 自定义算子开发）。
- **硬件**：支持 AscendC 的 Ascend AI 处理器（Atlas 系列 / A2 / 910B 等）。
- **操作系统**：Linux（x86_64 / aarch64）。
- **构建依赖**：`cmake`（≥ 3.10）、`make`、C++17 编译器（host 侧）。
- **测试依赖**：Python 3.x、`numpy`、`torch`、`torch_npu`（Ascend PyTorch 适配器）。

> 说明：本项目**只交付完整工程文件**，不要求在交付环境中编译、运行或测试。
> 上述依赖是后续在目标开发机上编译与验证时所需的条件。

## 4. 编译命令

在**已安装 CANN 工具包**的 Linux 开发机上：

```bash
# 1)（可选）检查环境是否就绪
export ASCEND_HOME=/usr/local/Ascend/ascend-toolkit/latest   # 按实际路径修改
bash scripts/check_env.sh

# 2) 构建（在工程根目录执行）
bash build.sh            # 产物输出到 ./build
bash build.sh --clean    # 先清理旧 build 目录再构建
```

构建产物：

- `build/lib/libatanh_host.so`：host 侧算子库（算子定义 / 形状推断 / tiling）。
- `build/kernel/atanh_kernel.o`：AscendC 核编译产物。

> 注意：CANN 不同版本的头文件路径、算子框架库名（`find_library` 中的 `NAMES`）
> 以及 AscendC 编译器路径（`ASCENDC_COMPILER`）可能略有差异。如编译报
> “找不到头文件 / 库”，请按本机工具包的实际路径调整 `op_host/CMakeLists.txt`
> 与 `op_kernel/CMakeLists.txt` 中的相应变量。

## 5. 验证方法

验证脚本统一放在 `scripts/` 下（不另建 `test/`、`tests/`）。

```bash
# 在工程根目录执行（需已完成编译并将算子接入 CANN 运行时）
python scripts/test_atanh.py
```

脚本流程：

1. 构造多组 4 维 float16 用例（数值均位于有效域 `|x| < 1`，覆盖零值、
   正负值、接近边界的取值等）。
2. 使用 NumPy 的 `np.arctanh` 作为**参考实现**（float64 计算后转 float16）。
3. 调用已构建的 `atanh` 算子，将设备输出与参考结果逐元素比对。

**接入说明**：算子的调用集中在 `test_atanh.py` 的 `call_atanh()` 函数中。
该函数示例假设算子已注册为 torch_npu 的 torch 算子（`torch.ops.ascend.atanh`）。
若你的算子通过 GE 图或 ACL C 接口暴露，只需修改这一个函数，脚本其余部分
（用例构造、参考实现、结果比对）保持不变。

**通过标准**：输出形状与输入一致，且每个元素与参考实现一致
（`np.allclose`，相对/绝对误差阈值 `1e-2`）。

## 6. 交付说明

- 工程根目录仅包含 `op_host/`、`op_kernel/`、`scripts/`、`build.sh`、
  `CMakeLists.txt`、`README.md` 六项。
- 交付目录及其子目录**不包含** `.git/`、`.gitignore`、`.gitattributes`、
  `.gitmodules`、`.gitkeep` 等 Git 文件/元数据，也不包含缓存、编译产物、
  日志、压缩包等无关文件。
- 不在课程仓库或交付目录中执行 `git init`。

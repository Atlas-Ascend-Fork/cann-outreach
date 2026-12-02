# add_custom 算子

## 1. 算子功能

`add_custom` 使用 Ascend C 编程语言实现，对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`：

```
z = x + y
```

- **算子名称**：`add_custom`
- **输入**：`x`、`y`（同 shape 的张量）
- **输出**：`z`（与输入同 shape）
- **Shape**：2 维 `[N2, N1]`
- **数据类型**：`float16`（half）
- **数据格式**：`ND`

实现要点：
- Kernel 侧采用标准 **PiPE 流水（CopyIn → Compute → CopyOut）** 与**双缓冲（BUFFER_NUM=2）**结构；
- Host 侧 Tiling 将数据按 32B 对齐切分为 `tileNum` 个分块，支持超出 UB 容量的大张量；
- 支持多 AI Core 并行（默认 8 核）。

## 2. 适用环境

| 项目 | 要求 |
| ---- | ---- |
| 硬件 | 昇腾 AI 处理器（默认注册 `ascend910b`，可按需在 `op_host/add_custom.cpp` 中增删 `AddConfig` 支持 `ascend310b`/`ascend910` 等） |
| 软件 | CANN Toolkit（Ascend C / ccec 编译器随包提供） |
| OS | Linux（x86_64 或 aarch64） |
| 依赖 | CMake ≥ 3.16、GCC（C++14）、Python 3（仅测试脚本需要 numpy） |

> 本工程生成时未绑定具体 CANN 版本；目标平台名称需与所装 CANN 包支持的芯片一致。

## 3. 工程结构

```
add_custom/
├── op_host/
│   ├── add_custom.cpp          # Host 侧：算子注册 + InferShape + Tiling 函数
│   └── add_custom_tiling.h     # Tiling 数据结构定义
├── op_kernel/
│   └── add_custom.cpp          # Kernel 侧：Ascend C 设备代码（KernelAdd）
├── scripts/
│   ├── add_custom_test.py      # 测试数据生成 + golden 结果
│   └── run_verify.sh           # 验证辅助脚本
├── build.sh                    # 构建入口
├── CMakeLists.txt              # 构建配置
└── README.md
```

## 4. 编译命令

```bash
# 方式一：使用构建入口（自动探测 CANN 路径）
bash build.sh

# 方式二：显式指定 CANN 包路径
bash build.sh /usr/local/Ascend/ascend-toolkit/latest
```

编译产物：`build/libcust_optiling.so`（Host 侧 tiling 库）。

如需将算子打包成可安装的 `.run` 包，可使用 CANN 的 `msopgen` 将本工程转换为标准算子工程模板后执行 `bash build.sh`（模板会自动完成 kernel 的 ccec 编译与打包）。

## 5. 验证方法

本工程已提供数据准备与比对脚本（测试脚本统一位于 `scripts/`）：

```bash
# 1) 生成 float16 测试数据与期望结果 golden（默认 shape 8x2048）
bash scripts/run_verify.sh          # 或: bash scripts/run_verify.sh 4 1024

# 2) 在昇腾环境执行算子得到输出 z.bin 后，与 golden 比对：
python3 -c "import numpy as np; z=np.fromfile('z.bin',dtype=np.float16); \
g=np.fromfile('scripts/output/z_golden.bin',dtype=np.float16); \
print('PASS' if np.allclose(z,g,rtol=1e-3,atol=1e-3) else 'FAIL')"
```

输出 `PASS` 表示算子计算结果与期望一致（容差 1e-3）。

> 说明：本交付仅包含完整工程文件，未执行编译、运行与测试；验证步骤需在已安装 CANN Toolkit 的昇腾环境上完成。

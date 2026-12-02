# add_custom 自定义算子（Ascend C）

## 1. 算子功能

对两个输入张量 `x`、`y` 执行**逐元素加法**，返回结果张量 `z`：

```
z = x + y
```

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom`（Kernel 入口函数名）/ `AddCustom`（算子注册名） |
| 输入 | `x`、`y`：张量 |
| 输出 | `z`：张量，`z[i] = x[i] + y[i]` |
| 形状 | 2 维，`[N2, N1]`，`x` 与 `y` 形状必须一致（不支持广播） |
| 数据类型 | `float16` |
| 数据格式 | `ND` |
| 计算单元 | 向量单元（Vector），按 AI Core 均分数据并行计算 |

## 2. 目录结构

```
add_custom/
├── op_host/                          # Host 侧实现
│   ├── add_custom.cpp                # Tiling 函数与算子注册
│   ├── add_custom_tiling.h           # Host / Kernel 共用的 Tiling 数据结构
│   ├── add_custom_def.yaml           # GE 算子定义文件（v2.0）
│   └── CMakeLists.txt                # Host 库构建配置
├── op_kernel/                        # Kernel 侧实现
│   ├── add_custom_kernel.cpp         # Ascend C Kernel（z = x + y）
│   └── CMakeLists.txt                # Kernel 编译配置（ccec）
├── scripts/                          # 辅助 / 验证脚本
│   ├── test_add_custom.py            # 算子正确性验证脚本
│   └── verify.sh                     # 环境与构建产物检查脚本
├── build.sh                          # 构建入口
├── CMakeLists.txt                    # 顶层构建配置
└── README.md                         # 本文档
```

## 3. 适用环境

| 项目 | 要求 |
| --- | --- |
| 操作系统 | Linux（CentOS 7.6+ / openEuler 20.03+ 等 CANN 支持的系统） |
| 硬件 | 昇腾 AI 处理器（Ascend910B / Ascend910，构建时可用 `ASCEND_CHIP` 指定） |
| CANN | 8.0.RC1 及以上（包含 Ascend C 框架与 `ccec` 编译工具） |
| Python | 3.7+（验证脚本使用 `numpy`；NPU 路径需 `torch` + 对应版本 `torch_npu`） |

> 说明：不同 CANN 版本的算子库目录布局与工具路径可能略有差异，安装步骤请以实际 CANN 版本的《自定义算子开发》文档为准。

## 4. 编译命令

```bash
# 1. 配置 CANN 环境变量（路径以实际安装为准）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2. 进入工程根目录
cd add_custom

# 3. 一键构建（默认目标芯片 Ascend910B，可用 ASCEND_CHIP 环境变量覆盖）
./build.sh

# 可选：清理构建产物
./build.sh clean
```

构建产物位于 `build/` 目录：

| 产物 | 说明 |
| --- | --- |
| `build/op_host/libadd_custom_ophost.so` | Host 侧库（Tiling 函数与算子注册） |
| `build/op_kernel/libadd_custom_kernel.so` | Kernel 侧库（由 AI Core 运行时加载） |
| `build/op_kernel/add_custom_kernel.o` | Kernel 设备对象文件 |

### 算子安装（验证前需要执行）

将构建产物与算子定义文件部署到 CANN 算子库路径（以 CANN 8.0.RC1 为例，具体目录以实际版本文档为准）：

```bash
# 算子定义文件
cp op_host/add_custom_def.yaml \
   ${ASCEND_HOME_PATH}/opp/built-in/op_proto/

# Host 侧库（Tiling）
cp build/op_host/libadd_custom_ophost.so \
   ${ASCEND_HOME_PATH}/opp/built-in/op_host/

# Kernel 侧库
cp build/op_kernel/libadd_custom_kernel.so \
   ${ASCEND_HOME_PATH}/opp/built-in/op_kernel/Ascend910B/
```

部署完成后，建议重新加载环境（或重启 `torch_npu` 进程）使新算子生效。

## 5. 验证方法

验证脚本统一位于 `scripts/` 目录：

### 5.1 环境与产物检查

```bash
bash scripts/verify.sh
```

检查 `ASCEND_HOME_PATH`、`ccec`、`python3`、`numpy` 是否就绪，以及构建产物是否齐全。

### 5.2 算子正确性验证

```bash
# 默认 shape [512, 1024]
python3 scripts/test_add_custom.py

# 自定义 shape 与随机种子
python3 scripts/test_add_custom.py --n2 256 --n1 2048 --seed 7
```

脚本流程：

1. 生成随机 `float16` 2 维张量 `x`、`y`（取值范围 `[-10, 10)`，避免 half 上溢）；
2. 在 CPU 上以 `float32` 累加计算参考结果 `z_ref`；
3. 将 `x`、`y` 上传 NPU，调用已安装的 `add_custom` 算子得到 `z_npu`；
4. 比较 `z_npu` 与 `z_ref`（`atol=1e-2, rtol=1e-2`），输出最大绝对误差并给出 `PASS` / `FAIL` 结论。

> 说明：若当前环境未安装 `torch_npu` 或算子尚未部署，脚本会跳过 NPU 路径并打印部署指引（此时退出码为 1）；NPU 路径全部通过时退出码为 0。

## 6. 实现说明

- **Tiling（`op_host/add_custom.cpp`）**：从 `OperatorDesc` 读取 `x`/`y` 形状并计算元素个数，校验 `x` 与 `y` 元素数一致；通过 `platform::Platform` 获取 AI Core 数量；切分策略为按 Core 均分、余数由最后一个 Core 承担。
- **Kernel（`op_kernel/add_custom_kernel.cpp`）**：每个 AI Core 通过 `GetBlockDim()` 取得自身序号，计算本 Core 处理区间；区间内按 32K 个元素（64KB）分块循环执行 `DataCopy（GM→L1）→ Add（向量加法）→ DataCopy（L1→GM）`；尾部不足一块时按实际长度处理，向量指令内部自动处理非对齐尾部。三个 L1 缓冲共 192KB，在 Ascend910/910B 的 L1 容量限制内。
- **约束**：本算子仅支持 `float16`、`ND` 格式、2 维 `[N2, N1]` 输入；输入输出元素数必须一致。

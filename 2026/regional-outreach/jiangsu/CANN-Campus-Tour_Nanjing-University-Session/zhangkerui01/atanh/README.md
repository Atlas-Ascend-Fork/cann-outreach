# atanh 自定义算子（Ascend C）

## 1. 算子功能

`atanh` 算子基于 AscendC（Ascend C）编程框架开发，对输入张量逐元素计算**反双曲正切**：

```
y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))
```

| 项目 | 说明 |
|------|------|
| 算子名称 | `atanh` |
| 输入 | 1 个：`x` |
| 输出 | 1 个：`y` |
| Shape | 4 维，如 `[N4, N3, N2, N1]`，输出形状与输入一致 |
| 数据类型 | float16（fp16） |
| 数据格式 | ND |
| 实现方式 | 输入提升为 float32 后按上述公式计算，结果写回 float16，保证精度 |

## 2. 工程目录结构

```
atanh/
├── build.sh                      # 构建入口脚本
├── CMakeLists.txt                # 构建配置（使用 CANN 内置算子构建模块）
├── README.md
├── op_host/
│   ├── atanh.cpp                 # Host 侧：原型注册、Shape/DataType 推导、Tiling 实现
│   └── atanh_tiling.h            # Tiling 结构定义（Host/Kernel 共用）
├── op_kernel/
│   └── atanh.cpp                 # Kernel 侧：核函数实现（多核 + tile 循环 + double buffer）
└── scripts/
    ├── gen_input_data.py         # 生成测试输入与期望输出数据
    └── verify_result.py          # 算子输出精度校验
```

## 3. 适用环境

| 依赖 | 要求 |
|------|------|
| 硬件 | 昇腾 AI 处理器（默认 Ascend910B 系列，可通过 `-v` 参数指定其他型号） |
| 软件 | CANN 开发套件（含 AscendC Kernel 构建模块，CMake >= 3.16） |
| 操作系统 | Linux（aarch64 / x86_64） |
| Python（仅验证脚本需要） | Python 3 + numpy |

构建前确认环境变量 `ASCEND_HOME_PATH` 指向 CANN 安装路径（如 `/usr/local/Ascend/ascend-toolkit/latest`），否则脚本会使用该默认路径。

## 4. 编译命令

在工程根目录执行：

```bash
# 使用默认芯片型号（Ascend910B4）
bash build.sh

# 或显式指定芯片型号（通过 npu-smi info 查询）
bash build.sh -v Ascend310P3
```

编译成功后在 `build_out/` 目录生成自定义算子安装包 `custom_opp_*.run`，部署到算子库：

```bash
./build_out/custom_opp_<target_os>_<target_architecture>.run
```

部署后算子将被安装至当前环境 OPP 算子库的 `vendors/customize` 目录，可通过 aclnn 单算子 API（`aclnnAtanh`）调用。

## 5. 验证方法

验证脚本统一位于 `scripts/` 目录（不另建 test/ 目录）。

### 5.1 生成测试数据

```bash
# 默认形状 4 3 2 5，生成 scripts/data/input.bin 与 scripts/data/golden.bin
python3 scripts/gen_input_data.py

# 或指定 4 维形状与输出目录
python3 scripts/gen_input_data.py 4 3 2 5 ./data
```

- `input.bin`：float16 随机输入（取值范围 (-0.9, 0.9)，避开 |x|=1 奇点）；
- `golden.bin`：float32 期望输出。

### 5.2 运行算子并校验

在业务/测试程序中通过 aclnn 单算子 API 调用 `atanh`（输入为 `input.bin` 的数据），将实际输出导出为 `output.bin`（float16 二进制），然后执行：

```bash
python3 scripts/verify_result.py scripts/data/input.bin scripts/data/golden.bin output.bin
```

脚本按 `rtol=1e-3, atol=1e-3` 逐元素对比，输出最大绝对误差与通过率，全部通过时打印 `RESULT: PASS`。

## 6. 实现要点说明

- **多核切分**：Host 侧 Tiling 按 AI Core Vector 核数将元素总数均分（向上取整），末核处理剩余元素；
- **核内循环**：单次 UB 计算长度上限 4096 元素（按 16 对齐），超出部分按 tile 循环搬运计算；
- **流水优化**：输入/输出队列采用 double buffer（`BUFFER_NUM=2`），MTE2 搬运、Vector 计算、MTE3 写回流水执行；
- **精度处理**：fp16 输入先 `Cast` 为 fp32，公式计算全程 fp32，最终 `CAST_RINT` 写回 fp16。

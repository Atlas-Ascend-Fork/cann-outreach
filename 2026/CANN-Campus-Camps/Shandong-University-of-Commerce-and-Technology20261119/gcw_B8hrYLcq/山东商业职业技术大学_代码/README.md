# 山东商业职业技术大学_代码

CANN 训练营（高校专场）算子实践项目，包含四个 Ascend C 矢量算子：

| 目录 | 任务 | 说明 |
| --- | --- | --- |
| `code/op_01_sub` | 减法 | 单文件样例工程（`kernel.asc` + `main.asc`），ACL 驱动 + 数据校验 |
| `code/op_02_mul` | 乘法 | 自定义算子工程（`op_host` + `op_kernel`），支持 float/float16 |
| `code/op_03_tanh` | 双曲正切 | 完整算子工程，含 UT 与 aclnn 调用示例 |
| `code/op_04_relu` | 激活函数 | 完整算子工程，含 UT 与 aclnn 调用示例 |

## 团队信息

- 提交团队：山东商业职业技术大学
- 提交者：gcw_B8hrYLcq
- 身份：学生

## 目录结构

```
山东商业职业技术大学_代码/
├── README.md
└── code/
    ├── op_01_sub/        # z = x - y
    ├── op_02_mul/        # z = x * y
    ├── op_03_tanh/       # y = tanh(x)
    └── op_04_relu/       # y = max(0, x)
```

## 环境要求

- CANN 工具链（已 `source set_env.sh`，设置 `ASCEND_HOME_PATH`）
- CMake 3.16 及以上，GCC 支持 C++17
- Ascend 910B 系列 NPU（运行 `op_01_sub` 的 NPU 模式与 `examples` 时必需）
- Python 3.8 及以上，`numpy>=1.24`（仅用于生成/校验数据）

## 快速开始

### op_01_sub（单文件样例）

```bash
cd code/op_01_sub
pip install -r requirements.txt
bash run.sh npu        # 无 NPU 时可用 bash run.sh cpu
```

脚本依次完成：编译 → 生成测试数据 → 运行算子 → 校验输出。

### op_02_mul（自定义算子工程）

```bash
cd code/op_02_mul
mkdir -p build && cd build
cmake .. -DASCEND_COMPUTE_UNIT=ascend910b -DCANNJUDGE_COMPILE_JOBS=4
cmake --build . --target all --parallel 4
```

编译产物为自定义算子包，可按需安装后通过 aclnn 接口调用。

### op_03_tanh / op_04_relu（完整算子工程）

```bash
cd code/op_03_tanh        # 或 code/op_04_relu
bash build.sh             # 编译并打包
bash build.sh -u          # 运行 UT（无需 NPU）
bash build.sh -e          # 运行 aclnn 示例（需要 NPU）
```

示例运行脚本会生成 `samples/build` 下的输入数据，执行算子后用 `samples/sample.py` 校验输出精度。

## 算子实现要点

- 多核切分：按 `GetBlockNum()`/`GetBlockIdx()` 划分 GM 偏移，保证各核负载均衡。
- 流水并行：`CopyIn → Compute → CopyOut` 三段式，配合 `TQue` 双缓冲与单缓冲按场景选择。
- 32B 对齐：数据搬运按 32 字节对齐计算元素步长，非对齐尾块使用 `DataCopyPad`。
- 精度处理：`tanh` 在 float 上完成中间计算，避免 float16 溢出与精度损失。

## 提交说明

项目按仓库规范提交到：

```
2026/CANN-Campus-Camps/Shandong-University-of-Commerce-and-Technology20261119/gcw_B8hrYLcq/山东商业职业技术大学_代码/
```
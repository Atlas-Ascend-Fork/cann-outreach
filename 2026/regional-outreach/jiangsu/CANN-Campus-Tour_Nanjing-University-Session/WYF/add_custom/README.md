# add_custom 自定义算子（Ascend C）

## 算子功能

`add_custom` 对两个输入张量 `x`、`y` 执行逐元素加法，输出结果张量 `z`。

数学表达式：

```text
z = x + y
```

张量属性：

| 项目 | 说明 |
| --- | --- |
| 输入 | `x`、`y`，Shape 均为二维 `[N2, N1]` |
| 输出 | `z`，Shape 与输入相同，为 `[N2, N1]` |
| 数据类型 | `float16` |
| 数据格式 | `ND` |

## 适用环境

- Ascend CANN 自定义算子开发环境，支持 Ascend C 的 Ascend NPU 平台。
- 需要已安装 CANN Toolkit、Ascend C 编译器及相关构建工具。
- 运行算子前需要加载 Ascend NPU 驱动与固件。
- 本工程仅生成完整算子工程文件；按本题要求不执行编译、运行算子或测试。

## 工程结构

```text
add_custom/
├── CMakeLists.txt
├── build.sh
├── README.md
├── op_host/
│   ├── add_custom.cpp
│   └── add_custom_tiling.h
├── op_kernel/
│   └── add_custom.cpp
└── scripts/
    ├── verify_add_custom.py
    └── run_all.sh
```

## 编译命令

在 Linux 环境中进入工程根目录执行：

```bash
cd add_custom
bash build.sh
```

构建产物默认生成到工程根目录的 `output/` 目录下，通常为算子离线推理模型文件：

```text
output/add_custom.om
```

如果实际 CANN 安装路径或芯片版本不同，可通过环境变量指定：

```bash
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
export SOC_VERSION=Ascend310B
bash build.sh
```

常用可选参数：

```bash
SOC_VERSION=Ascend310B          # 目标 Soc 版本
BUILD_TYPE=Release              # 构建类型，默认 Release
CANN_INSTALL_DIR=/usr/local/Ascend/ascend-toolkit/latest
```

## 验证方法

验证前请确保已完成编译，并且运行环境已正确加载 CANN 运行依赖。

一键验证：

```bash
cd add_custom
bash scripts/run_all.sh
```

或手动执行 Python 验证脚本：

```bash
python3 scripts/verify_add_custom.py \
  --model output/add_custom.om \
  --shape 8,16
```

验证脚本会构造二维 `float16` 输入张量，调用 NPU 执行 `add_custom`，并与 CPU/Numpy 计算的 `x + y` 结果进行比对。若误差在允许范围内则验证通过。

也可使用自定义 Shape：

```bash
python3 scripts/verify_add_custom.py \
  --model output/add_custom.om \
  --shape 128,512
```

## 注意事项

- `x` 和 `y` 必须具有相同 Shape，且为二维 `[N2, N1]`。
- 输入输出数据类型必须为 `float16`。
- 本工程不要求初始化 Git 仓库，也不应提交 Git 元数据、编译产物、缓存或日志。
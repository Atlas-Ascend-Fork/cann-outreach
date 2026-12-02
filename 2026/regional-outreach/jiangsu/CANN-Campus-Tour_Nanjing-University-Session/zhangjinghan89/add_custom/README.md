# add_custom 自定义算子工程

## 1. 算子功能

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom`（算子类型 `AddCustom`） |
| 算子功能 | 逐元素加法，`z = x + y` |
| 输入 | `x`、`y`：二维张量，Shape 为 `[N2, N1]`，数据类型 `float16`，数据格式 `ND` |
| 输出 | `z`：二维张量，Shape 为 `[N2, N1]`（与 `x` 一致），数据类型 `float16`，数据格式 `ND` |
| 执行位置 | AI Core（SIMD），使用 Ascend C 编程语言实现 |

实现方式：

- **Host 侧**：`TilingFunc` 在 Host 侧计算数据划分——将 `N2 * N1` 个元素按元素数均分给
  `BLOCK_NUM` 个 AI Core（余数由前 `perBlockRemainder` 个核各多承担 1 个），通过
  `AddCustomTilingData` 将划分信息传递给 Kernel 侧；`InferShape` / `InferDataType`
  保证输出与输入 shape、数据类型一致。
- **Kernel 侧**：每个 AI Core 负责一段连续元素，使用 `TQue` 双缓冲按
  `TILE_LENGTH` 个元素为单位在 GM 与 UB 之间分块搬运，向量单元执行 `Add` 计算后
  写回 GM，搬运与计算流水重叠。

## 2. 工程结构

```
add_custom/
├── CMakeLists.txt             # 顶层构建配置：声明算子包，挂载 op_host / op_kernel 子目录
├── build.sh                   # 构建入口脚本
├── README.md                  # 本文档
├── op_host/                   # Host 侧实现与 Tiling 文件
│   ├── CMakeLists.txt         # Host 侧构建配置（aclnn 代码生成、Tiling 库、算子 API 库）
│   ├── add_custom.cpp         # 算子原型注册、InferShape/InferDataType、Tiling 函数
│   ├── add_custom_tiling.h    # Tiling 数据结构定义（Host 与 Kernel 共用）
│   └── add_custom_tiling.cpp  # Tiling 数据划分计算实现
├── op_kernel/                 # Kernel 侧实现
│   ├── CMakeLists.txt         # Kernel 侧构建配置
│   └── add_custom.cpp         # Ascend C 核函数（双缓冲流水 + 向量 Add）
└── scripts/                   # 辅助脚本与验证脚本
    ├── run_test.sh            # 一键验证脚本（编译并运行验证程序）
    └── test_aclnn/            # ACL 单算子 API（aclnn）验证程序
        ├── CMakeLists.txt     # 验证程序构建配置
        └── main.cpp           # 验证程序：aclnnAddCustom 调用算子并比对结果
```

## 3. 适用环境

- **硬件**：默认 Ascend 910B（Atlas 200I/500 A2 推理产品、Atlas A2 训练/推理系列产品）；
  其他 SoC 可通过 `-DASCEND_SOC_SERIES=<soc>` 指定（如 `ascend310b3`），并需同步修改
  `op_host/add_custom.cpp` 中的 `AddConfig` 与 `BLOCK_NUM`（AIV Core 数，Ascend310B3 为 8）。
- **操作系统**：Linux（CANN 软件包与算子编译工具链支持 Linux）。
- **软件**：CANN ≥ 8.5.0（提供 `npu_op_*` CMake 接口与 `gert` Tiling 接口）。
- **工具链**：CMake ≥ 3.19，GCC/G++ ≥ 7.5，Python 3，Make。
- **环境变量**：编译与运行前需加载 CANN 环境：
  `source /usr/local/Ascend/cann/set_env.sh`（路径以 CANN 软件包实际安装路径为准）。

## 4. 编译命令

```bash
cd add_custom
source /usr/local/Ascend/cann/set_env.sh

# 一键构建（默认目标 ascend910b1）
./build.sh

# 或指定构建目标
./build.sh ascend910b1
```

以上等价于以下手动构建步骤：

```bash
cmake -S . -B build -DASCEND_SOC_SERIES=ascend910b1
cmake --build build --target binary package --parallel 8
```

构建成功后，`build/` 目录下生成 `.run` 格式的算子安装包 `custom_opp_*.run`
（包含核函数二进制、Tiling 动态库与 aclnn 单算子 API 库及头文件）。

## 5. 部署

```bash
./build/custom_opp_*.run
```

默认安装到 `$ASCEND_OPP_PATH/vendors/customize/` 目录：

```
customize
├── op_api        # 单算子 API 头文件和动态库（aclnn_add_custom.h、libcust_opapi.so）
├── op_impl       # 核函数二进制（.o）和 Tiling 动态库
├── scripts       # 算子包维护脚本
└── version.info  # 版本信息
```

## 6. 验证方法

部署完成后，执行验证脚本：

```bash
bash scripts/run_test.sh
```

脚本会编译并运行 `scripts/test_aclnn` 下的 ACL 单算子 API（aclnn）验证程序
（输入 Shape 为 `[8, 256]`、float16、ND 格式），终端输出 `test pass` 即表示
算子功能验证通过；若输出 `test failed`、`ACL Error` 或动态库 `not found` 类错误，
请依次检查：CANN 环境变量是否已加载、算子是否已正确部署、Host/Kernel 侧代码是否按
第 2 节结构正确编写。

手动验证步骤（与脚本等价）：

```bash
cd scripts/test_aclnn
mkdir -p build && cd build
cmake ../ -DCANN_INSTALL_PREFIX=/usr/local/Ascend/cann
make -j
cd ..
./output/execute_add_op
```

## 7. 使用注意

1. 输入 Shape 为任意二维 `[N2, N1]`，数据类型固定 `float16`，格式 `ND`，算子不限制数据规模。
2. `op_host/add_custom.cpp` 中的 `BLOCK_NUM`（默认 24）为参与划分的 AIV Core 数，
   需与实际 AI 处理器一致。
3. 本工程不含任何编译产物、缓存、日志或压缩包；`build/`、`scripts/test_aclnn/build/`、
   `scripts/test_aclnn/output/` 为编译时生成，无需随源码拷贝。

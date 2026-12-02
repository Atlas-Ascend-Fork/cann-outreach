# add_custom 自定义算子工程

基于 Ascend C 编程框架构建的自定义算子 `add_custom`，对两个输入张量 `x`、`y`
执行逐元素加法，返回结果张量 `z`，数学公式为：

```
z = x + y
```

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom` |
| 输入 | `x`、`y`（必选，float16，ND 格式） |
| 输出 | `z`（必选，float16，ND 格式） |
| 形状 | 2 维，如 `[N2, N1]`；`z` 与 `x` 同 shape |
| 执行单元 | AI Core（SIMD） |

## 工程结构

```
add_custom
├── CMakeLists.txt            # 工程构建配置（声明算子包、添加子目录）
├── build.sh                  # 构建入口脚本
├── README.md                 # 本说明文档
├── op_host/                  # Host 侧实现
│   ├── add_custom.cpp        # 算子原型注册、Shape/DataType 推导、Tiling 实现
│   ├── add_custom_tiling.h   # Tiling 数据结构定义（Host/Kernel 共用）
│   └── CMakeLists.txt        # Host 侧构建（aclnn 代码生成 + Host 库编译）
├── op_kernel/                # Kernel 侧实现
│   ├── add_custom.cpp        # 核函数实现（Ascend C）
│   └── CMakeLists.txt        # Kernel 侧构建配置
└── scripts/                  # 辅助与验证脚本
    └── test_add_custom.py    # 算子功能验证脚本（aclnn 接口 + NumPy 参照）
```

## 适用环境

- **CANN 软件版本**：CANN 8.0 及以上（使用 `npu_op_package` / `npu_op_code_gen` /
  `npu_op_kernel_sources` 等 CMake 接口，`find_package(ASC)` 由 CANN 提供）。
- **AI 处理器**：默认构建目标为 `Ascend910B3`（Atlas A2 系列）。
  更换硬件时，需**同时**修改以下两处并保持取值一致（不区分大小写）：
  1. `CMakeLists.txt` 中的 `ASCEND_SOC_SERIES`（或构建时通过
     `ASCEND_SOC_SERIES=<目标> ./build.sh` 覆盖）；
  2. `op_host/add_custom.cpp` 中的 `.AddConfig("<目标>")`。
  各产品形态对应的取值以所安装 CANN 版本的官方说明为准。
- **编译环境**：Linux x86_64（昇腾官方开发机），已安装 CANN 并已执行
  `source set_env.bash` 配置环境变量；cmake ≥ 3.19。
- **验证环境**（运行 `scripts/test_add_custom.py` 时）：额外需要 Python 3 与 numpy，
  且算子已完成编译、部署（见下文）。

## 编译

在算子工程根目录（`add_custom/`）执行：

```bash
# 1. 配置 CANN 环境变量（路径按实际安装位置调整）
source /usr/local/Ascend/ascend-toolkit/set_env.bash

# 2. 一键构建（配置 + 编译 + 打包）
./build.sh
```

等价的手动命令：

```bash
cmake -S . -B build -DASCEND_SOC_SERIES=Ascend910B3
cmake --build build --target binary package --parallel 8
```

构建成功后，`build/` 目录下生成 `.run` 格式的算子安装包（如
`build/custom_opp_customize_*.run`），其中包含核函数二进制、Tiling 动态库、
aclnn 单算子 API 头文件与动态库。

## 部署

在算子工程根目录执行安装包：

```bash
./build/custom_opp_*.run
```

安装完成后，算子被部署到 `$ASCEND_OPP_PATH/vendors/customize/` 下：

```
customize
├── op_api        # 单算子 API 头文件（aclnn_add_custom.h）和动态库（libcust_opapi.so）
├── op_impl       # 核函数二进制（.o）和 Tiling 动态库
├── scripts       # 算子包维护脚本
└── version.info  # 版本信息
```

如需直接调用 aclnn 接口，请设置单算子 API 库的搜索路径：

```bash
export LD_LIBRARY_PATH=/usr/local/Ascend/cann/opp/vendors/customize/op_api/lib/:${LD_LIBRARY_PATH}
```

## 验证方法

验证脚本统一放在 `scripts/` 目录下。完成上述编译与部署后，执行：

```bash
python scripts/test_add_custom.py
```

脚本行为：

1. 通过 ctypes 加载 ACL 运行时（`libascendcl.so`）与单算子 API 动态库
   （`libcust_opapi.so`）；
2. 构造多组 float16、ND 格式的 2 维输入张量（含非整除 AI Core 数的尾部场景）；
3. 按两段式接口调用算子：`aclnnAddCustomGetWorkspaceSize` → `aclnnAddCustom`；
4. 将 NPU 输出与 NumPy 参照实现 `z_ref = x + y` 逐元素比对（带浮点容差）；
5. 全部用例通过时输出 `ALL TESTS PASSED` 并以退出码 0 结束，否则输出失败详情
   并以非 0 退出码结束。

## 实现说明

- **Tiling**：Host 侧 `TilingFunc` 取输入 `x` 展平后的元素总数写入
  `AddCustomTilingData.totalLength`，并设置参与计算的 AI Core 数为 8
  （`op_host/add_custom.cpp` 中 `NUM_BLOCKS`，可按需调整）；本算子不需要
  workspace。
- **Kernel**：`totalLength` 在各 AI Core 间均分（前若干 Core 各多处理 1 个元素，
  处理尾部），每个 Core 再按 `TILE_LEN = 2048` 个元素分块，执行
  “MTE2 GM→UB 搬入 → Vector 相加 → MTE3 UB→GM 写回”，阶段间使用
  `PipeBarrier<PIPE_ALL>` 全流水同步。该实现不要求数据总量满足特定整除关系，
  适用于任意 2 维 float16 输入。
- **同步策略**：采用全流水屏障以保证正确性；如需进一步提升吞吐，可改写为
  双缓冲 + `SetFlag`/`WaitFlag` 的流水化实现（参考昇腾社区 Ascend C 编程指南）。

## 注意事项

- 本工程的 Kernel 通过 `#include "../op_host/add_custom_tiling.h"` 引用 Tiling
  头文件，请勿移动 `op_host/add_custom_tiling.h` 或 `op_kernel/add_custom.cpp`
  的相对位置。
- 构建目标 `Ascend910B3` 仅为默认值；在 910B 之外的卡型上运行前，请先按
  “适用环境”一节修改两处配置。
- 交付目录不包含任何 Git 元数据、缓存与编译产物；`build/` 目录由构建时生成。

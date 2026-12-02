# add_custom 自定义算子（Ascend C）

## 1. 算子功能

| 项目 | 说明 |
| --- | --- |
| 算子名称 | add_custom（注册名 `AddCustom`） |
| 功能 | 逐元素加法：`z = x + y` |
| 输入 | `x`、`y`：同形状 2D 张量，shape 为 `[N2, N1]` |
| 输出 | `z`：shape 为 `[N2, N1]`，与输入同形状 |
| 数据类型 | float16（FP16） |
| 数据格式 | ND |
| Kernel 语言 | Ascend C |

实现说明：

- **Host 侧（op_host/）**：负责算子注册（`REGISTER_OP`）、输入校验与 shape 推断（`GetInferShape`）、
  tiling 计算（`TilingAddCustom`）。
- **Kernel 侧（op_kernel/）**：将 2D 张量一维化后按 AI 核均分为连续段，核内按块循环执行
  “`DataCopy` 取数 → `Add` 向量加法 → `DataCopy` 回写”，覆盖非对齐尾块场景。

## 2. 目录结构

```
add_custom/
├── CMakeLists.txt                     # 顶层构建配置
├── build.sh                           # 构建入口
├── README.md
├── op_host/                           # Host 侧实现
│   ├── CMakeLists.txt
│   ├── config/
│   │   └── tiling.json                # tiling 配置
│   ├── inc/
│   │   └── tiling.h                   # tiling 数据结构与函数声明
│   ├── proto/
│   │   └── add_custom.proto           # 算子 proto 定义
│   └── src/
│       ├── add_custom_tiling.cpp      # tiling 计算
│       └── op_def.cc                  # 算子注册与 shape 推断
├── op_kernel/                         # Kernel 侧实现
│   ├── CMakeLists.txt
│   └── add_custom.cpp                 # Ascend C kernel
└── scripts/                           # 辅助与验证脚本
    ├── validate_add_custom.cc         # ACL 功能验证程序
    └── run_validate.sh                # 编译并执行验证程序
```

## 3. 适用环境

| 项目 | 要求 |
| --- | --- |
| 硬件 | 支持 Ascend C 的昇腾 AI 处理器（如 910B / 310B / 310P 等 A2/A3 架构） |
| 操作系统 | Linux（x86_64 或 aarch64） |
| CANN | 8.0.RC1 及以上（包含 Ascend C 与 opus 算子定义框架） |
| 构建工具 | g++（C++17）、CMake ≥ 3.16 |
| 环境变量 | 构建/验证前须已执行 `source $ASCEND_HOME_PATH/set_env.sh` |

## 4. 编译命令

```bash
# 1. 进入工程根目录
cd add_custom

# 2. 设置 CANN 环境
source $ASCEND_HOME_PATH/set_env.sh

# 3. 构建并安装（产物安装到 $ASCEND_HOME_PATH/custom_install/ascendc/ops）
./build.sh
```

构建成功后产物如下：

| 产物 | 路径 |
| --- | --- |
| Host 库 | `$ASCEND_HOME_PATH/custom_install/ascendc/ops/host_ops/opskernel/libadd_custom_host.so` |
| Kernel 库 | `$ASCEND_HOME_PATH/custom_install/ascendc/ops/kernel_ops/kernels/libadd_custom.so` |
| tiling 配置 | `$ASCEND_HOME_PATH/custom_install/ascendc/ops/host_ops/tiling/tiling.json` |

后续任何调用该算子的进程，都需先设置自定义算子查找路径：

```bash
export ASCEND_CUSTOM_OPP_PATH=$ASCEND_HOME_PATH/custom_install/ascendc/ops
```

## 5. 验证方法

测试/验证脚本统一位于 `scripts/`：

```bash
# 一键验证：自动设置 ASCEND_CUSTOM_OPP_PATH，编译并运行 ACL 验证程序
cd add_custom
./scripts/run_validate.sh
```

验证程序 `scripts/validate_add_custom.cc` 的流程：

1. 初始化 ACL 并设置设备（device 0）；
2. 生成 shape 为 `[8, 64]` 的两个 float16 张量 `x`、`y`（N1 取 64，非 32 的整数倍，
   用于覆盖向量尾块路径），数据按 float16 量化后上板，host 参考值与设备上输入严格一致；
3. 构建 `OpDesc`（3 个 float16、ND、2D 张量），通过 `AscendCLaunchKernelWithTiling`
   启动 `AddCustom` kernel（tiling 由 Host 侧注册的 tiling 函数自动生成）；
4. 读回 `z`，与 host 计算的 `x + y` 逐元素数值比对，容差 2e-2（float16 精度）。

验证通过时输出 `[PASS] ...`，脚本以 0 退出；失败时输出 `[FAIL]` 及不一致元素详情，
脚本以非 0 退出。

如需在业务代码中调用，可按第 4 节设置 `ASCEND_CUSTOM_OPP_PATH` 后，在框架侧
（如 torch_npu / C++ ACL）调用 `AddCustom` 算子进行集成验证。

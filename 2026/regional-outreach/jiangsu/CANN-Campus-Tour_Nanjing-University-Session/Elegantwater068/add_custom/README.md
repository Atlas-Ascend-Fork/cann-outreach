# add_custom 自定义算子

基于 **Ascend C** 实现的自定义算子 `add_custom`，对两个输入张量 `x`、`y` 执行逐元素加法，输出结果张量 `z`。

## 算子功能

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom` |
| 数学公式 | `z = x + y` |
| 输入 | `x`、`y` |
| 输出 | `z` |
| 张量形状 | 2 维 `[N2, N1]` |
| 数据类型 | `float16` |
| 数据格式 | `ND` |

算子将整张量按固定块大小 `BLOCK_SIZE`（16384 个元素）切分为若干“整块”与一个“尾部”，逐块完成 **GM→UB 搬运 → MTE2 加法 → UB→GM 写回**，从而支持任意 `N2`、`N1` 组合。

## 工程结构

```
add_custom/
├── op_host/                     # Host 侧实现
│   ├── CMakeLists.txt           #   Host 库构建配置
│   ├── include/
│   │   └── tiling.h             #   Tiling 数据结构定义（Host/Kernel 共享）
│   └── src/
│       ├── op_def.cc            #   算子定义与注册
│       └── tiling.cc            #   Tiling 计算
├── op_kernel/                   # Kernel 侧实现
│   ├── CMakeLists.txt           #   Kernel 构建配置
│   └── add_custom.cc            #   Kernel 计算实现
├── scripts/                     # 辅助脚本与验证脚本
│   ├── get_soc_name.sh          #   获取目标 SoC 名称
│   ├── install.sh               #   算子包安装
│   └── verify_add_custom.py     #   算子验证脚本
├── build.sh                     # 构建入口
├── CMakeLists.txt               # 顶层 CMake 配置
└── README.md                    # 本文档
```

## 适用环境

| 环境项 | 要求 |
| --- | --- |
| 操作系统 | Linux（推荐 CentOS 7.6 / openEuler 20.03 及以上） |
| 芯片 | Ascend 910B / 310P 系列 AI Processor |
| CANN | CANN 7.0 / 8.0 及以上（含 Ascend C 开发套件） |
| 编译器 | 支持 Ascend C 的 CANN 工具链（由 CANN 提供） |
| Python | 3.7+（验证脚本使用，需安装 `torch` 与 `torch_npu`） |

> 需先完成 CANN 安装并 `source` 对应的 `set_env.sh`，使 `CANN_PACKAGE_PATH` / `ASCEND_TOOLKIT_HOME` 等环境变量生效。

## 编译命令

工程根目录提供统一构建入口 `build.sh`，一次完成“环境检查 → SoC 识别 → CMake 配置 → 编译 → 安装”：

```bash
# 1. 进入工程目录
cd add_custom

# 2. 赋予执行权限（如未赋予）
chmod +x build.sh scripts/*.sh

# 3. 执行构建
./build.sh

# 4. 如需清理构建产物
./build.sh clean
```

等价的手工 CMake 流程（供参考）：

```bash
mkdir -p build && cd build
cmake .. -DASCEND_SOC_NAME=Ascend910B1
make -j
cd ..
bash scripts/install.sh
```

> 目标 SoC 名称可通过 `bash scripts/get_soc_name.sh` 查询，并通过 `-DASCEND_SOC_NAME=<名称>` 指定。

## 验证方法

算子验证脚本统一放置在 `scripts/` 下：`scripts/verify_add_custom.py`。

1. 完成构建与安装（见“编译命令”）。
2. 确认已安装 `torch`、`torch_npu` 且 Ascend 环境已 `source`。
3. 按算子实际注册方式调整脚本中的 `call_add_custom` 绑定（默认示例使用 `torch.ops.add_custom.add_custom`）。
4. 执行验证：

```bash
python scripts/verify_add_custom.py
```

脚本覆盖以下用例并比对 PyTorch 原生加法参考结果：

| 用例 | 形状 `[N2, N1]` | 验证点 |
| --- | --- | --- |
| 单元素 | `[1, 1]` | 最小输入 |
| 常规 | `[4, 8]`、`[3, 16]` | 常规形状 |
| 非整块 | `[2, 129]` | 尾部处理逻辑 |
| 整块 | `[8, 16384]` | 恰好整数个 block |
| 整块+尾部 | `[8, 16400]` | 多 block 与尾部组合 |

全部用例输出 `[PASS]` 且最终提示“全部用例通过”即为验证成功。

## 说明

- 本工程仅包含算子源码与构建/验证脚本，不含 Git 元数据、编译产物、日志或缓存。
- `BLOCK_SIZE` 在 `op_host/src/tiling.cc` 与 `op_kernel/add_custom.cc` 中需保持一致（当前均为 16384）。

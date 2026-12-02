# add_custom 自定义算子

## 一、算子功能

`add_custom` 是一个基于 **Ascend C** 实现的逐元素加法自定义算子，对两个输入张量执行逐元素相加，返回结果张量：

$$z = x + y$$

| 项目 | 说明 |
|------|------|
| 算子名称 | `add_custom` |
| 输入 | `x`：2 维张量，float16，ND 格式 |
| 输入 | `y`：2 维张量，float16，ND 格式 |
| 输出 | `z`：2 维张量，float16，ND 格式 |
| 数学公式 | `z = x + y`（逐元素加法） |
| 形状 | 2 维，如 `[N2, N1]`，`x`、`y` 形状须一致 |
| 数据类型 | `float16` |
| 数据格式 | `ND` |

## 二、适用环境

| 环境项 | 要求 |
|--------|------|
| 硬件 | Ascend AI 处理器（如 Ascend 910B / 310B，以实际为准） |
| 软件 | CANN 8.x（含 Ascend C 开发套件） |
| 操作系统 | Ubuntu 20.04 / 22.04（x86_64）或麒麟 V10（aarch64） |
| 编译器 | GCC 7.3+（Host 侧）/ Ascend C 工具链（Kernel 侧） |
| 依赖 | CMake 3.13+、Python 3.7+（验证脚本） |

> 使用前请先 source CANN 的环境脚本（如 `ascend-toolkit/set_env.sh`），确保 `ASCEND_HOME` 已正确配置。

## 三、工程结构

```
add_custom/
├── op_host/                  # Host 侧实现
│   ├── CMakeLists.txt        # Host 侧构建配置
│   ├── add_custom.def        # 算子定义（OpDef）
│   ├── include/
│   │   └── add_custom_tiling.h    # tiling 数据结构（Host/Kernel 共用）
│   └── src/
│       └── add_custom_tiling.cpp  # tiling 切分实现
├── op_kernel/                # Kernel 侧实现
│   ├── CMakeLists.txt        # Kernel 侧构建配置
│   └── add_custom.cpp        # Ascend C 算子 Kernel
├── scripts/                  # 辅助 / 测试 / 验证脚本
│   ├── test_add_custom.py    # 功能验证脚本（Python）
│   └── verify.sh             # 一键构建 + 验证
├── build.sh                  # 构建入口脚本
├── CMakeLists.txt            # 顶层构建配置
└── README.md                 # 本说明文档
```

## 四、编译

### 4.1 准备环境

```bash
# source CANN 环境变量（按实际安装路径调整）
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

### 4.2 一键构建

```bash
cd add_custom
# 可选：指定目标 SoC，默认为 Ascend910B
export SOC_VERSION=Ascend910B
bash build.sh
```

构建完成后，产物位于 `build/` 目录：

- `build/op_host/libadd_custom_tiling.so`：Host 侧 tiling 动态库
- `build/op_kernel/add_custom.cubin`：Kernel 侧计算核

> `build/` 为编译生成内容，不随源码交付。

## 五、验证

### 5.1 一键验证（构建 + 测试）

```bash
bash scripts/verify.sh
```

### 5.2 仅运行测试

```bash
python3 scripts/test_add_custom.py
```

测试内容：

1. 生成多个 2 维 float16 随机输入张量 `x`、`y`（如 `[2, 8]`、`[8, 64]`、`[16, 128]`）；
2. 调用 `add_custom` 算子计算 `z = x + y`；
3. 将算子输出与 CPU（NumPy）参考结果比对，在 float16 容差范围内一致即通过。

> 验证脚本中 `run_operator` 的调用入口默认示例为 MindSpore 自定义算子；
> 若算子以 ACL 或自研运行时方式注册，请在该函数内替换为对应调用方式。

## 六、算子实现说明

- **Tiling（切分）**：Host 侧按 UB 容量（32KB，float16 每元素 2 字节，即每 tile 16384 个元素）
  将输入张量切分为若干 tile，并统计总元素数、tile 数与 tile 长度，随算子下发到 Kernel 侧。
- **Kernel（计算核）**：各 AI Core 依据自身编号（`GetBlockID()`）与核数（`GetBlockNum()`）
  领取对应的 tile 区间，将 GM 数据搬运到 UB，执行 `Add` 逐元素加法，再将结果写回 GM；
  最后一个 tile 自动处理尾部不足一个 tile 的元素。
- **数据类型**：全程使用 `__fp16`（float16）；ND 格式下逐元素加法不涉及数据重排/转置。

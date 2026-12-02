# atanh 自定义算子（AscendC）

## 算子功能

实现逐元素反双曲正切算子：

```
y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))
```

- 算子类型（OpType）：`AtanhCustom`（避免与 CANN 内置算子 Atanh 重名）
- Kernel 入口函数：`atanh_custom`
- 输入：1 个，名称 `x`，数据类型 float16，数据格式 ND，4 维 shape `[N4, N3, N2, N1]`
- 输出：1 个，名称 `y`，数据类型 float16，数据格式 ND，shape 与输入相同
- 计算方式：Host 侧 Tiling 将整张量按元素总数视为一维向量切分为多段连续数据，
  分配给多个 AICore 并行计算；Kernel 侧每核调用 AscendC 数学库 `Atanh` 接口完成逐元素计算。

> 约束：AscendC 数学库 `Atanh` 接口要求输入值域位于 `(-0.99, -0.001)` 或
> `(0.001, 0.99)` 区间内，超出该范围（含 0 与 ±1）的输出结果无效，
> 实际使用时需保证输入数据值域在该范围内。

## 适用环境

| 项目 | 要求 |
| --- | --- |
| CANN 工具链 | CANN 8.x（Ascend C / 自定义算子开发套件） |
| 目标芯片 | Ascend 910B（可通过构建参数 `SOC` 切换） |
| 编译器 | CANN 自带 AscendC 编译器（Kernel 侧）、Host 编译器（Host 侧） |
| Python（验证用） | Python 3 + numpy + torch + torch_npu |
| 硬件（验证用） | Atlas 服务器上 NPU 设备可用 |

## 工程结构

```
atanh_custom/
├── build.sh                    # 构建入口
├── CMakeLists.txt              # 顶层构建配置
├── README.md                   # 本说明文件
├── op_host/                    # Host 侧实现与 tiling 文件
│   ├── CMakeLists.txt          # Host 侧构建配置
│   ├── atanh_custom.cpp        # 算子原型定义、shape/数据类型推导、Tiling 实现
│   ├── atanh_tiling.h          # TilingData 定义（Host / Kernel 共享）
│   └── atanh_tiling_defines.h  # tiling 常量定义
├── op_kernel/                  # Kernel 侧实现
│   ├── CMakeLists.txt          # Kernel 侧构建配置
│   ├── atanh_custom.h          # Kernel 核心计算函数
│   └── atanh_custom.cpp        # Kernel 入口函数
└── scripts/                    # 辅助脚本与验证脚本
    ├── verify_atanh.py         # 算子结果验证脚本
    └── clean.sh                # 构建产物清理脚本
```

## 编译命令

1. 准备 CANN 环境（示例）：

```bash
# source CANN 安装环境，例如：
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
```

2. 执行构建：

```bash
cd atanh_custom
./build.sh
```

可选环境变量：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `ASCEND_HOME_PATH` | `/usr/local/Ascend/ascend-toolkit/latest` | CANN 工具链安装目录 |
| `SOC` | `ascend910b` | 目标芯片 |
| `BUILD_TYPE` | `Release` | 构建类型 |

构建产物输出至 `build/output` 目录。

## 验证方法

编译完成后，使用 `scripts/` 下的验证脚本检查算子功能正确性：

```bash
cd atanh_custom
python scripts/verify_atanh.py --plugin <自定义算子插件 .so 路径> --shape 4 8 4 16
```

验证脚本流程：
1. 加载编译生成的自定义算子插件；
2. 生成 4 维 `[N4, N3, N2, N1]` 的 float16 随机输入
   （值域 `(-0.99, -0.001) ∪ (0.001, 0.99)`，满足 Atanh 接口约束）；
3. 在 NPU 上调用算子得到输出；
4. 与 numpy `arctanh` 参考实现逐元素对比，打印最大/平均误差与通过情况，
   全部通过时退出码为 0。

清理构建产物：

```bash
./scripts/clean.sh
```

## 实现说明

- Host 侧（`op_host/atanh_custom.cpp`）：
  - `AtanhCustom` OpDef 原型声明输入 `x` / 输出 `y` 均为 float16 + ND，
    注册 Tiling 函数与 shape / 数据类型推导函数；
  - `optiling::TilingFunc` 根据输入总元素数与可用 AICore 核数计算
    `blockNum / numPerCore / tailNum / tmpBufferSize` 等 tiling 参数，
    数据按 4 维张量元素的一维顺序切分为连续段，尾段数据由最后一个核处理。
- Kernel 侧（`op_kernel/`）：
  - 入口函数 `atanh_custom` 读取 TilingData，各核按 `coreId * numPerCore`
    定位各自处理的 GM 数据段；
  - `AtanhCompute` 使用 `TPipe` 管理 UB 队列，`DataCopy` 完成 GM -> UB 搬运，
    调用 AscendC 数学库 `Atanh` 接口计算（临时空间大小经 Tiling 传入），
    计算结果经 `DataCopy` 写回 GM。

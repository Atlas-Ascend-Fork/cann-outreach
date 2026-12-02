# add_custom 算子

使用 Ascend C 编程语言实现的逐元素加法自定义算子：**z = x + y**。

## 算子功能

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom` |
| 功能 | 对两个输入张量执行逐元素加法 |
| 数学公式 | `z = x + y` |
| 输入 | `x`：2 维张量 `[N2, N1]`，float16，ND 格式；`y`：2 维张量 `[N2, N1]`，float16，ND 格式 |
| 输出 | `z`：2 维张量 `[N2, N1]`（shape 与 `x` 相同），float16，ND 格式 |
| Shape 约束 | `x`、`y` 均为 2 维 `[N2, N1]`，且 `x`、`y` shape 必须一致 |
| 数据类型 | float16 |
| 数据格式 | ND |

## 目录结构

```text
add_custom/
├── CMakeLists.txt               # 顶层构建配置
├── README.md                    # 本文档
├── build.sh                     # 构建入口
├── op_host/                     # Host 侧实现
│   ├── CMakeLists.txt           # host 侧构建配置
│   ├── add_custom.proto         # 算子定义（opdef proto）
│   ├── add_custom.cpp           # OpDef：shape / 数据类型 / 格式推导
│   ├── add_custom_tiling.cpp    # Tiling 数据计算
│   └── include/
│       └── add_custom_tiling.h  # Tiling 结构定义（host / kernel 共用）
├── op_kernel/                   # Kernel 侧实现
│   ├── CMakeLists.txt           # kernel 侧构建配置
│   └── add_custom_kernel.cpp    # Ascend C kernel（向量化 Load -> Add -> Store）
└── scripts/                     # 辅助与验证脚本
    ├── run_test.sh              # 构建 + 验证入口
    └── verify_add_custom.py     # 验证脚本（产物检查 + CPU 参考实现）
```

## 适用环境

- CANN 工具包：8.x（含 Ascend C 算子开发框架）
- 硬件：对应 CANN 版本支持的昇腾 AI 处理器（910 系列 / 310 系列等）
- 编译环境：Linux（x86_64 / aarch64）+ gcc/g++（C++17）+ CMake ≥ 3.16
- 环境变量：`ASCEND_HOME_PATH` 指向 CANN 安装路径（由 `set_env.sh` 自动导出）

## 编译

```bash
# 1. 加载 CANN 环境
source /usr/local/Ascend/ascend-toolkit/set_env.sh   # 按实际安装路径调整

# 2. 构建算子
cd add_custom
bash build.sh
```

构建产物位于 `build/` 目录：

| 产物 | 说明 |
| --- | --- |
| `build/lib/libopapi_add_custom.so` | Host 侧 OpDef / tiling 动态库 |
| `build/lib/add_custom.pb` | 算子定义文件（由 proto 编译生成） |
| `build/kernels/add_custom.o` | Kernel 目标文件 |

## 验证

```bash
bash scripts/run_test.sh
```

脚本包含两项验证：

1. **构建产物完整性检查**：确认 opapi .so、opdef .pb、kernel .o 三类产物齐全；
2. **CPU 参考实现检查**：按 float16、2 维 `[N2, N1]` 校验 `z = x + y` 的数值语义（依赖 numpy）。

### 上板验证（可选）

将构建产物部署到 CANN 自定义算子目录（路径以实际 CANN 目录结构为准，aarch64 下将 `x86_64-linux` 替换为 `aarch64-linux`）：

```bash
cp build/lib/libopapi_add_custom.so  ${ASCEND_HOME_PATH}/x86_64-linux/lib64/
cp build/lib/add_custom.pb           ${ASCEND_HOME_PATH}/x86_64-linux/share/ascend/atb/ops/custom/
cp build/kernels/add_custom.o        ${ASCEND_HOME_PATH}/x86_64-linux/share/ascend/atb/ops/kernel/
```

随后构建包含 `add_custom` 的模型（例如通过 `atc` 转换生成 OM，或 PyTorch + `torch_npu`），在 NPU 上运行并与 CPU 参考结果（`z = x + y`，float16）对比，即完成数值正确性验证。

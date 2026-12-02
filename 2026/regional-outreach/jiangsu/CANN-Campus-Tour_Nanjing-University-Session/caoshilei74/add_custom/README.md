# add_custom 自定义算子

## 1. 算子功能

`add_custom` 算子对两个输入张量 `x`、`y` 执行逐元素加法，输出结果张量 `z`：

```
z = x + y
```

| 项目 | 说明 |
| --- | --- |
| 算子名称 | 注册名 `AddCustom`（CANN 注册名采用大驼峰规范，工程与文件名使用 `add_custom`） |
| 输入 | `x`、`y`：两个形状相同的 2 维张量 |
| 输出 | `z`：与输入形状相同的 2 维张量 |
| 数据格式 | ND |
| 数据类型 | float16 (fp16) |
| Shape 约束 | 2 维 `[N2, N1]`，且 `x.shape == y.shape == z.shape`，各维大小 > 0 |
| 计算方式 | 逐元素相加；Kernel 侧按 block（每 block 8 个元素）切分数据，由多个 AI Core 并行执行向量加法 |

## 2. 适用环境

- 操作系统：Linux（x86_64 或 aarch64）
- CANN：8.0 及以上版本（Ascend C API）
- 硬件：昇腾 910B 系列 AI 处理器（Ascend C 指令集）
- 软件依赖：
  - CMake 3.10 及以上
  - Python 3.7 及以上（验证脚本依赖与 CANN 版本匹配的 `torch` 与 `torch_npu`）
- 环境变量：执行 `source $ASCEND_HOME_PATH/set_env.sh`（提供 `ASCEND_HOME_PATH` / `ASCEND_AISTUDIO_HOME`）

## 3. 工程结构

```
add_custom/
├── build.sh                  # 构建入口脚本
├── CMakeLists.txt            # 顶层构建配置
├── README.md                 # 本说明文档
├── op_host/                  # Host 侧实现
│   ├── CMakeLists.txt
│   ├── include/
│   │   └── add_custom_tiling.h    # Tiling 数据结构定义
│   ├── registry/
│   │   └── add_custom_def.cc      # 算子注册（OpDef、Shape/DataType 推断）
│   └── src/
│       └── add_custom_tiling.cpp  # Tiling 计算逻辑
├── op_kernel/                # Kernel 侧实现（Ascend C）
│   ├── CMakeLists.txt
│   └── add_custom.cpp             # 算子 Kernel 入口与计算逻辑
└── scripts/                  # 辅助脚本及测试/验证脚本
    ├── package.sh             # 打包脚本：将编译产物整理为自定义算子包
    └── test_add_custom.py     # 功能验证脚本（NPU 上运行并对比 CPU 参考结果）
```

## 4. 编译

在配置好 CANN 的 Linux 环境中执行：

```bash
# 1. 加载 CANN 环境变量（路径以实际安装位置为准）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2. 进入工程根目录并执行构建
cd add_custom
bash build.sh
```

构建产物：

| 产物 | 路径 |
| --- | --- |
| Host 库（Tiling 函数 + 算子注册信息） | `build/op_host/libadd_custom_host.so` |
| Kernel 库（AI Core 计算代码） | `build/op_kernel/` 下的 `add_custom_kernel` 目标产物（.so） |

## 5. 验证

### 5.1 打包自定义算子

```bash
bash scripts/package.sh
```

生成 CANN 自定义算子包目录 `output/add_custom_op/`：

```
output/add_custom_op/
└── operator/
    └── add_custom/
        └── bin/
            ├── libadd_custom_host.so
            └── add_custom_kernel.so
```

### 5.2 运行功能验证

```bash
# 设置自定义算子路径后运行验证脚本（需已安装与 CANN 匹配的 torch 与 torch_npu）
export ASCEND_CUSTOM_OPP_PATH=$(pwd)/output/add_custom_op
python3 scripts/test_add_custom.py
```

验证脚本流程：

1. 随机生成 fp16 输入 `x`、`y`，Shape 为 `[N2, N1]`（默认 `2 512`，可通过 `--shape` 修改）；
2. 将输入迁移到 NPU，调用 `AddCustom` 算子得到 `z`；
3. 在 CPU 上计算参考结果 `x + y`；
4. 将结果回传 CPU，使用 `torch.allclose`（fp16 容差）逐元素比对，通过则输出 `PASS`。

可选参数：

- `--shape N2 N1`：指定输入张量 Shape，默认 `2 512`；
- `--device`：指定 NPU 设备编号，默认 `0`。

## 6. 注意事项

- 本算子仅支持 2 维 ND 格式 fp16 张量；Host 侧 Shape 推断与 Tiling 会对非 2 维、形状不一致或空张量等非法输入返回错误。
- `build/`、`output/` 为编译与打包产物目录，构建后生成，不属于工程源码，交付时不包含。
- 若验证脚本提示找不到算子，请确认：已完成编译与打包、`ASCEND_CUSTOM_OPP_PATH` 设置正确，并在设置该环境变量后重新启动 Python 进程。

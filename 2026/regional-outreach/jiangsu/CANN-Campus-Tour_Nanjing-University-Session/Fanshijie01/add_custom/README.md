# add_custom 算子

## 1. 算子功能

`add_custom` 是一个使用 Ascend C 编程语言实现的自定义算子，对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`：

```
z = x + y
```

| 属性 | 说明 |
| ---- | ---- |
| 算子名称 | add_custom |
| 数学公式 | z = x + y |
| 输入 | x：float16 张量；y：float16 张量 |
| 输出 | z：float16 张量 |
| Shape | 2 维，如 [N2, N1] |
| 数据格式 | ND |
| 支持芯片 | AI Core（如 ascend910b3，可在 build.sh 中通过 `-v` 修改） |

## 2. 目录结构

```
add_custom/
├── op_host/               # Host 侧实现
│   ├── add_custom.cpp     #   shape 推导、数据类型推导、tiling 实现
│   └── add_custom_tiling.h#   tiling 数据结构定义
├── op_kernel/             # Kernel 侧实现
│   └── add_custom.cpp     #   AI Core 上的加法核函数（double buffer 流水）
├── scripts/               # 辅助脚本
│   ├── gen_data.py        #   生成测试输入与 golden 数据
│   └── verify.py          #   运行算子并对比验证
├── build.sh               # 构建入口
├── CMakeLists.txt         # 构建配置
└── README.md              # 本文件
```

## 3. 适用环境

- 操作系统：Linux（aarch64 或 x86_64）
- CANN 软件包：ascend-toolkit（含 compiler/ccec、tiling_api、ascendcl 等组件）
- Python 3.x（仅运行 scripts/ 下的辅助脚本需要，且需安装 numpy；verify.py 需 CANN acl Python 接口）
- 硬件：搭载昇腾 AI 处理器的设备（用于实际运行验证；仅编译无需设备）

## 4. 编译方法

在工程根目录执行：

```bash
bash build.sh -v ascend910b3   # 芯片型号按实际环境修改，如 ascend310b1
```

编译产物输出在 `build_out/` 目录。Host 侧动态库与 Kernel 侧 `.o` 文件由 CMake 统一编排。

> 环境变量 `ASCEND_CANN_PACKAGE_RUN_PATH` 可指定 CANN 安装路径，默认为 `/usr/local/Ascend/ascend-toolkit/latest`。

## 5. 验证方法

测试脚本统一放在 `scripts/` 目录：

1. 生成测试数据（float16，形状 [8, 4096]）：

   ```bash
   python3 scripts/gen_data.py
   ```

   会在 `scripts/data/` 下生成 `x.bin`、`y.bin` 和期望输出 `z_golden.bin`。

2. 运行验证脚本，将算子实际输出与 golden 数据逐元素对比：

   ```bash
   python3 scripts/verify.py
   ```

   > 注意：`verify.py` 中算子的实际调用部分（模型加载与执行）需按实际部署方式（acl 单算子模型或 CANN 算子二进制）补全后运行；脚本已提供数据加载与对比校验框架。

3. 判定标准：算子输出与 golden 数据最大误差为 0（float16 精确加法）即验证通过。

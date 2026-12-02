# add_custom 算子

基于 Ascend C 编程语言实现的逐元素加法自定义算子。

## 算子功能

对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`：

```
z = x + y
```

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom` |
| 输入 | `x`、`y`（均为张量） |
| 输出 | `z`（张量） |
| 数学公式 | `z = x + y`（逐元素） |
| Shape | 2 维，如 `[N2, N1]` |
| 数据类型 | float16 |
| 数据格式 | ND |

## 目录结构

```
add_custom/
├── op_host/                 # Host 侧实现
│   ├── add_custom.cpp       # 算子原型定义（输入/输出/属性注册）
│   ├── add_custom_tiling.cpp# Tiling 实现（分块策略、核内参数下发）
│   └── add_custom_tiling.h  # Tiling 数据结构定义
├── op_kernel/               # Kernel 侧实现
│   └── add_custom.cpp       # Ascend C Device 侧算子实现
├── scripts/                 # 辅助与测试脚本
│   ├── gen_data.py          # 生成测试输入 x/y 及期望输出 golden
│   ├── verify_result.py     # 校验算子输出与 golden 是否一致
│   └── run_test.sh          # 端到端验证脚本（生成数据→编译→部署→校验）
├── build.sh                 # 构建入口
├── CMakeLists.txt           # 构建配置
└── README.md                # 本文件
```

## 适用环境

- 硬件：昇腾 AI 处理器（Ascend 310P / Ascend 910 等支持 Ascend C 的型号）
- 软件：CANN Toolkit（Ascend C 开发套件）最新版本
- 操作系统：Linux（aarch64 / x86_64）
- 依赖：Python 3.x（numpy，用于测试脚本）、bash、cmake >= 3.16

使用前需设置 CANN 环境变量（或确认默认路径 `/usr/local/Ascend/ascend-toolkit/latest` 存在）：

```bash
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
source ${ASCEND_HOME_PATH}/bin/setenv
```

## 编译命令

```bash
bash build.sh
```

- 构建产物输出到 `build_out/` 目录（自定义算子包 `.zip` 等）。
- verbose 模式：`bash build.sh -v`。

## 验证方法

测试脚本统一放在 `scripts/` 目录，一键执行：

```bash
bash scripts/run_test.sh
```

也可分步执行：

1. 生成测试数据（float16，shape `[8, 16]`，同时生成期望输出 golden）：

   ```bash
   python3 scripts/gen_data.py
   ```

2. 编译算子：

   ```bash
   bash build.sh
   ```

3. 部署算子包到 CANN 环境后，通过 ACL/pyACL 用例调用 `add_custom` 算子，得到输出 `z.bin`。

4. 校验结果：

   ```bash
   python3 scripts/verify_result.py <path/to/z.bin> data/golden.bin
   ```

   校验通过时输出 `PASS: z matches golden.`，否则输出最大误差并返回非零退出码。

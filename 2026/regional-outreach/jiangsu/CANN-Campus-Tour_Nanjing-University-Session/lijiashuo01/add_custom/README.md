# add_custom 算子开发样例

## 1. 算子简介

`add_custom` 是使用 Ascend C 编程语言实现的逐元素加法（Element-wise Add）自定义算子。

- **数学公式**：`z = x + y`
- **输入**：`x`、`y`，两个张量
- **输出**：`z`，结果张量
- **Shape**：2 维 `[N2, N1]`
- **数据类型**：float16
- **数据格式**：ND
- **支持平台**：Atlas A2（Ascend 910B）系列 AI 处理器（可按需在 `op_host/add_custom.cpp` 中增删 SoC 版本）

## 2. 目录结构

```
add_custom
├── build.sh                  # 构建入口脚本
├── CMakeLists.txt            # 构建配置
├── README.md                 # 说明文档
├── op_host                   # Host 侧实现
│   ├── add_custom.cpp        # 算子注册与 tiling 逻辑
│   └── add_custom_tiling.h   # tiling 结构体定义
├── op_kernel                 # Kernel 侧实现
│   └── add_custom.cpp        # Ascend C kernel 实现
└── scripts                   # 辅助与验证脚本
    ├── gen_data.py           # 生成输入数据与金标
    ├── run_add_custom.py     # 端到端运行与验证
    └── verify_result.py      # 结果比对
```

## 3. 适用环境

| 项目 | 要求 |
|------|------|
| 硬件 | Atlas A2 训练系列产品（Ascend 910B） |
| 操作系统 | Ubuntu 18.04/20.04、EulerOS 2.x 等 Linux |
| CANN 版本 | 8.0.RC1 及以上（Ascend C 开源基线） |
| Python | 3.7 及以上（验证脚本使用） |
| 依赖 | numpy、CANN Toolkit（含 ascendc 编译器） |

> 使用前请确保已安装 CANN Toolkit，并执行：
> `source /usr/local/Ascend/ascend-toolkit/set_env.sh`

## 4. 编译方法

在工程根目录执行：

```bash
bash build.sh
```

- 编译产物位于 `build_out/` 目录，包含自定义算子包 `custom_opp_*.run` 与测试可执行文件。
- 指定其他 SoC 版本或开启详细日志可参考 `build.sh` 中的注释修改。
- 如使用非默认 CANN 安装路径，请先导出环境变量：
  `export ASCEND_HOME_PATH=/your/cann/path`

安装算子包（部署到当前 CANN 环境，需 root 权限）：

```bash
cd build_out
./custom_opp_*.run
```

## 5. 验证方法

1. **生成测试数据**（在 `scripts/` 目录下）：

   ```bash
   cd scripts
   python3 gen_data.py 8 16     # 生成 [8, 16] 的 x.bin / y.bin / golden.bin
   ```

2. **一键运行算子并验证**：

   ```bash
   python3 run_add_custom.py
   ```

3. **单独比对结果**（算子输出 `z.bin` 与金标 `golden.bin`）：

   ```bash
   python3 verify_result.py 1e-3
   ```

输出 `[PASS]` 表示结果验证通过；`[FAIL]` 表示误差超出阈值，请检查算子实现或数据生成配置。

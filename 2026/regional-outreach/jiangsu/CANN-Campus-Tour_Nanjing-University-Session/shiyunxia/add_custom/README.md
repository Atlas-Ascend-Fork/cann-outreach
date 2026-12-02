# add_custom 算子（Ascend C）

## 1. 算子功能

`add_custom` 对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`：

```
z = x + y
```

| 项目 | 说明 |
|------|------|
| 算子名称 | add_custom |
| 输入 | x、y（Tensor） |
| 输出 | z（Tensor） |
| Shape | 2 维，如 [N2, N1] |
| 数据类型 | float16（half） |
| 数据格式 | ND |
| 实现语言 | Ascend C |

Kernel 侧采用双缓冲（double buffering）流水，按 tiling 计算的 `tileNum` 分段循环处理，Host 侧通过 TilingFunc 计算元素总数并下发 tiling 数据。

## 2. 适用环境

- 昇腾 AI 处理器：Ascend 910B / 910 / 310P（已在 op_host 中注册）
- CANN Toolkit 5.0 及以上版本（需包含 Ascend C 编译框架）
- 操作系统：Linux（EulerOS / Ubuntu 等，aarch64 或 x86_64）
- 依赖：Python 3（用于 scripts/ 下的数据生成与结果校验脚本）

> 需要先安装 CANN Toolkit 并配置环境变量：
> ```bash
> source ${ASCEND_HOME_PATH}/bin/setenv.bash
> ```

## 3. 工程结构

```
add_custom/
├── op_host/
│   ├── add_custom.cpp          # Host 侧实现（算子注册、tiling）
│   └── add_custom_tiling.h     # Tiling 数据结构定义
├── op_kernel/
│   └── add_custom.cpp          # Kernel 侧实现（Ascend C）
├── scripts/
│   ├── gen_data.py             # 生成输入数据 x.bin / y.bin
│   ├── verify_result.py        # 校验 z.bin 与 x + y 是否一致
│   └── run_verify.sh           # 端到端验证辅助脚本
├── build.sh                    # 构建入口
├── CMakeLists.txt              # 构建配置
└── README.md
```

## 4. 编译方法

在工程根目录执行：

```bash
bash build.sh          # NPU 模式（默认）
bash build.sh CPU      # CPU 模式（x86 仿真验证）
```

构建产物位于 `build/` 目录。NPU 模式下 Host 侧编译为 `libadd_custom_host.so`，Kernel 侧编译为对应 AI Core 的 kernel 文件。

## 5. 验证方法

1. 编译通过后，生成输入数据：

   ```bash
   python3 scripts/gen_data.py 8 16    # shape = [8, 16]，float16
   ```

2. 运行算子（NPU 模式）得到输出 `z.bin`。

3. 校验结果：

   ```bash
   python3 scripts/verify_result.py
   ```

   输出 `PASS: max diff = ...` 表示结果与 `x + y` 期望值一致。

也可以使用一体化辅助脚本（需先编译出可执行文件）：

```bash
bash scripts/run_verify.sh ./build/add_custom_npu 8 16
```

## 6. 说明

- 本工程仅包含源码与脚本，不包含任何编译产物、日志或 Git 元数据。
- tiling 中 `tileNum` 固定为 8；当元素总数过小时自动缩小以保证每段至少 1 个元素。

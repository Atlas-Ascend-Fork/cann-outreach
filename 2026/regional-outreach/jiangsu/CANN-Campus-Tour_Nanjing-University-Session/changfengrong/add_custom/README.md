# add_custom 算子

## 1. 算子功能

`add_custom` 是使用 Ascend C 编程语言实现的逐元素加法算子。

- 数学公式：`z = x + y`
- 输入：`x`、`y`，两个 float16 张量
- 输出：`z`，与输入同 shape 的 float16 张量
- Shape：2 维 `[N2, N1]`（任意非零大小）
- 数据格式：ND
- 支持多核并行：Host 侧按核数对总元素数进行切分（32 字节对齐），Kernel 侧使用双缓冲流水（CopyIn → Compute → CopyOut）

## 2. 适用环境

| 项目 | 要求 |
| ---- | ---- |
| 硬件 | 昇腾 AI 处理器（Ascend 系列芯片） |
| 软件 | CANN Toolkit（配套的 Ascend C 编译器与算子库） |
| Python | Python 3.7+（仅测试脚本需要，依赖 numpy） |
| OS | Linux（aarch64 或 x86_64 均可） |

## 3. 工程目录

```
add_custom/
├── op_host/                  # Host 侧实现
│   ├── add_custom.cpp        # 算子注册、shape 推导、tiling 计算
│   └── add_custom_tiling.h   # Tiling 数据结构定义
├── op_kernel/                # Kernel 侧实现
│   └── add_custom_kernel.cpp # Ascend C kernel（Add 指令实现 z = x + y）
├── scripts/                  # 辅助与测试脚本
│   ├── gen_data.py           # 生成测试输入 x/y 与参考结果 golden
│   ├── verify_result.py      # 比对算子输出 z 与 golden
│   └── run_test.sh           # 端到端验证入口
├── build.sh                  # 构建入口
├── CMakeLists.txt            # 构建配置
└── README.md
```

## 4. 编译命令

```bash
# 先加载 CANN 环境（按实际安装路径调整）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 构建算子
bash build.sh
```

构建产物输出到 `out/` 目录。

## 5. 验证方法

测试脚本统一位于 `scripts/`：

```bash
# 1. 生成测试数据（默认 shape=[4,8]，可通过环境变量 N2/N1 调整）
N2=4 N1=8 python3 scripts/gen_data.py --n2 4 --n1 8

# 2. 构建算子
bash build.sh

# 3. 在 Ascend 环境运行算子得到输出 z.bin（使用 CANN 算子执行器/acl 推理方式加载）

# 4. 校验结果
python3 scripts/verify_result.py z.bin golden.bin
```

也可使用一键脚本：

```bash
bash scripts/run_test.sh
```

校验通过的标准：`z` 与 `golden` 的最大误差 `max_diff < 1e-3`，脚本输出 `[PASS]`。

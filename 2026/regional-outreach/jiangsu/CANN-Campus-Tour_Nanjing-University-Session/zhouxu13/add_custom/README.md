# add_custom 算子工程

基于 Ascend C 编程语言实现的逐元素加法算子，面向昇腾（Ascend）AI Core。

## 算子功能

对两个输入张量 x、y 执行逐元素加法，返回结果张量 z：

```
z = x + y
```

| 属性 | 约束 |
| --- | --- |
| 输入 | x、y，2 维张量，Shape 为 `[N2, N1]` |
| 输出 | z，2 维张量，Shape 为 `[N2, N1]`，与输入相同 |
| 数据类型 | float16 |
| 数据格式 | ND（连续排布） |
| 运行位置 | AI Core（单核 single 编译形态） |

Kernel 侧采用三级缓冲（输入级 -> 计算级 -> 输出级）与双缓冲流水，
按固定 BASE 块（512 个 fp16 元素，1024 字节，满足 32 字节对齐）搬运，
不足一块的尾量由尾块分支处理，支持任意 `[N2, N1]` 形状。

## 目录结构

```
add_custom/
├── build.sh                  # 构建入口
├── CMakeLists.txt             # 构建配置
├── README.md
├── op_host/                  # Host 侧实现
│   ├── add_custom.cpp         #   算子信息库注册入口
│   ├── add_custom_prototype.h #   算子原型（输入输出声明）
│   ├── add_custom_tiling.h    #   tiling 参数结构（与 Kernel 侧一致）
│   └── add_custom_tiling.cpp  #   tiling 计算（N2 * N1 -> totalEltCount）
├── op_kernel/                 # Kernel 侧实现
│   ├── add_custom.h             # Kernel 公共常量（BASE 块、缓冲数量）
│   ├── add_custom.cpp          # Kernel 入口：搬运-计算-回写流水
│   └── add_custom_tiling.h      # Kernel 侧 tiling 参数读取定义
└── scripts/                  # 辅助与验证脚本
    ├── gen_data.py       #   生成 fp16 测试输入与 CPU 参考输出
    ├── verify_result.py  #   NPU 结果与参考结果比对
    └── run_test.sh        #   验证入口（数据生成 -> NPU 执行 -> 比对）
```

## 适用环境

| 依赖 | 要求 |
| --- | --- |
| 硬件 | 昇腾 AI 处理器（Ascend 系列，AI Core 架构） |
| CANN | 已安装 ascend-toolkit，并设置 `ASCEND_TOOLKIT_HOME` 或 `ASCEND_HOME_PATH`（如 `source /usr/local/Ascend/ascend-toolkit/set_env.sh`） |
| 构建工具 | cmake >= 3.16、make、bash |
| 验证脚本 | Python3 + numpy |

## 编译命令

```bash
cd add_custom
bash build.sh          # 首次构建，产物输出到 build/out/
bash build.sh clean    # 清理构建目录
```

构建产物（位于 `build/out/`）：

- `add_custom.o`：Kernel 侧 AI Core binary
- `libadd_custom_host.so`：Host 侧算子库（含 tiling 与注册信息）

## 验证方法

测试与验证脚本统一位于 `scripts/`：

```bash
# 一键验证：生成数据 -> NPU 执行算子 -> 与 CPU 参考比对
bash scripts/run_test.sh --shape 1024 512

# 或分步执行：
python3 scripts/gen_data.py --shape 1024 512 --outdir output   # 生成 x.bin / y.bin / z_ref.bin
# （将 output/z.bin 由 NPU 侧执行产物放入 output/ 后）
python3 scripts/verify_result.py --z output/z.bin --ref output/z_ref.bin
```

`verify_result.py` 对 fp16 结果采用 `rtol=1e-3`（默认）逐元素容差比对，
全部元素通过时输出 `PASS`，否则打印前若干个失配元素并返回非零退出码。

说明：`run_test.sh` 中 NPU 单算子执行命令使用 `ait_run`（CANN 单算子调试工具），
不同 CANN 版本工具名可能不同（如 `npu_single_op` 等），请按本机环境替换对应命令，
只要保证产出 `output/z.bin` 即可复用后续比对步骤。

# atanh 算子（AscendC）

## 1. 算子功能

`atanh` 为反双曲正切算子，基于 AscendC 框架开发，对输入张量逐元素计算：

```
y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))
```

- 算子名称：`atanh`
- 输入：`x`，1 个，float16，4 维 `[N4, N3, N2, N1]`，数据格式 ND
- 输出：`y`，1 个，float16，与输入同形同格式
- 定义域：`|x| < 1`（输入应在此范围内，否则结果无定义）
- 并行策略：Host 侧按 AI Core 数量切分数据，Kernel 侧采用 double buffering
  与分 tile 循环处理，尾块使用 `DataCopyPad` 支持任意长度。

## 2. 适用环境

| 项目 | 要求 |
| --- | --- |
| 硬件 | Atlas 系列 AI 处理器（如 Atlas A2 / Ascend 910B 系列） |
| 软件 | CANN Toolkit 8.0 及以上（含 AscendC 开发框架、ccec 编译器） |
| 操作系统 | Linux（aarch64 / x86_64） |
| 依赖 | Python 3.7+（仅验证脚本需要，需安装 numpy） |

使用前请先设置 CANN 环境变量：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

## 3. 工程结构

```
atanh/
├── op_host/            # Host 侧：算子原型注册、shape 推导、tiling
│   ├── atanh.cpp
│   └── atanh_tiling.h
├── op_kernel/          # Kernel 侧：AI Core 上的计算实现
│   └── atanh.cpp
├── scripts/            # 辅助与验证脚本
│   ├── gen_data.py     # 生成输入数据
│   ├── verify.py       # 输出精度验证
│   ├── build_kernel.sh # 备用编译脚本（不依赖 cmake）
│   └── run_verify.sh   # 一键验证脚本
├── build.sh            # 构建入口
├── CMakeLists.txt      # 构建配置
└── README.md
```

## 4. 编译命令

```bash
bash build.sh
```

- 可用环境变量覆盖默认配置：
  - `ASCEND_HOME_PATH`：CANN 安装目录，默认 `/usr/local/Ascend/ascend-toolkit/latest`
  - `SOC_VERSION`：目标芯片型号，默认 `ascend910b1`
- 编译产物输出至 `build_out/`（Host 侧动态库 `libophost.so` 与 Kernel 侧 `.o` 文件）。
- 若环境中无 cmake，可运行备用脚本：`bash scripts/build_kernel.sh`。

## 5. 验证方法

测试与验证脚本统一放在 `scripts/` 目录，步骤如下：

1. 生成输入数据（float16，定义域内随机取值）：

   ```bash
   python3 scripts/gen_data.py --length 4096 --output input.bin
   ```

2. 将 `input.bin` 作为算子输入执行（通过单算子调用接口或端侧推理框架触发），
   得到输出 `output.bin`。

3. 校验输出精度（脚本以 float32 精度计算参考值并与输出逐元素比较）：

   ```bash
   python3 scripts/verify.py --input input.bin --output output.bin
   # 输出 [PASS] 即验证通过，默认容差 rtol=1e-2, atol=1e-3
   ```

也可使用一键脚本完成第 1、3 步：

```bash
bash scripts/run_verify.sh 4096
```

## 6. 说明

- 算子按一维数据流处理 4 维张量，逐元素计算与具体 shape 无关，因此
  tiling 仅使用元素总数；shape 推导阶段会校验输入必须为 4 维。
- Kernel 计算公式使用基础向量指令（Add/Sub/Div/Ln/Muls）组合实现，
  不依赖特定版本的高阶数学 API，兼容性更好。

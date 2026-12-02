# atanh 算子（AscendC）

基于 AscendC 框架开发的 atanh（反双曲正切）自定义算子。

## 一、算子功能

对输入张量逐元素计算反双曲正切函数：

```
y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))
```

- **算子名称**：atanh
- **输入**：1 个，`x`，float16，4 维 shape `[N4, N3, N2, N1]`，数据格式 ND，取值范围需在 `(-1, 1)` 内
- **输出**：1 个，`y`，float16，shape 与输入相同，数据格式 ND

## 二、适用环境

| 项目 | 要求 |
| --- | --- |
| 硬件 | Atlas A2 训练系列（ascend910b，如 910B3）等昇腾 AI 处理器 |
| CANN 版本 | 8.x 及以上 |
| 操作系统 | Linux（x86_64 或 aarch64） |
| 依赖 | CANN Toolkit、NNAE 驱动固件、Python 3.x（仅验证脚本需要） |

## 三、工程结构

```
atanh/
├── op_host/               # Host 侧实现
│   ├── atanh.cpp          # 算子注册与 tiling 实现
│   └── atanh_tiling.h     # tiling 数据结构定义
├── op_kernel/             # Kernel 侧实现
│   └── atanh.cpp          # AscendC 核函数（FP16，ND）
├── scripts/               # 辅助脚本与验证脚本
│   ├── build_kernel.sh    # Kernel 编译脚本
│   ├── gen_data.py        # 测试输入数据生成
│   ├── launch_kernel.py   # 设备侧 KernelLaunch 运行脚本
│   ├── verify_result.py   # 结果比对验证
│   └── run_test.sh        # 端到端验证入口
├── build.sh               # 构建入口
├── CMakeLists.txt         # 构建配置
└── README.md              # 本文件
```

## 四、编译命令

```bash
# 已安装 CANN Toolkit 的环境下
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
bash build.sh
```

- 可通过环境变量 `SOC_VERSION` 指定芯片型号，默认 `ascend910b3`：
  `SOC_VERSION=ascend910b3 bash build.sh`
- 可通过环境变量 `ASCEND_HOME_PATH` 指定 CANN 安装路径。
- 编译产物输出到 `dist/` 目录（host 库 `libatanh_host.so` 与核函数 `atanh_<SOC_VERSION>.o`）。

## 五、验证方法

一键端到端验证（编译 -> 造数 -> 设备运行 -> 比对）：

```bash
bash scripts/run_test.sh            # 默认 ascend910b3
# 或指定芯片型号
bash scripts/run_test.sh ascend910b3
```

分步执行：

1. 生成输入数据（4 维 shape，float16，取值范围 `(-1, 1)`）：
   ```bash
   python3 scripts/gen_data.py --shape 4 8 8 8 --output ./dist/data/x.bin
   ```
2. 设备侧运行核函数：
   ```bash
   python3 scripts/launch_kernel.py \
       --kernel ./dist/atanh_ascend910b3.o \
       --input ./dist/data/x.bin \
       --output ./dist/data/y.bin \
       --shape 4 8 8 8
   ```
3. 与 NumPy 参考值逐元素比对（`np.arctanh`）：
   ```bash
   python3 scripts/verify_result.py \
       --input ./dist/data/x.bin \
       --output ./dist/data/y.bin \
       --shape 4 8 8 8
   ```
   输出 `PASS` 表示验证通过（默认容差 rtol=atol=1e-3，符合 float16 精度）。

## 六、实现说明

- **Tiling**：Host 侧按 4 维 shape 元素总数 `totalLength` 平铺处理，默认使用 8 个 AI Core，每个 Core 内部再分片（双缓冲流水）；分片大小按 float16 的 32B 对齐（16 个元素）取整，尾部通过 `lastTileLength` 处理。
- **Kernel**：使用 AscendC 高阶 API `Atanh(y, x, count)` 计算反双曲正切；`Process` 中按 `CopyIn -> Compute -> CopyOut` 三段流水处理每个分片。

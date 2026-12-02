# Atanh 自定义算子 (AscendC)

基于昇腾 CANN / AscendC 框架实现的 `Atanh` 自定义算子。

## 算子规格

| 项目 | 规格 |
|---|---|
| 算子名称 | Atanh |
| 输入 | x: 4维 `[N4, N3, N2, N1]`, float16, ND |
| 输出 | y: 4维 `[N4, N3, N2, N1]`, float16, ND |
| 数据格式 | ND |
| 开发框架 | AscendC (CANN 8.x) |

数学定义:

```
atanh(x) = 0.5 * ln((1 + x) / (1 - x)) = 0.5 * (ln(1 + x) - ln(1 - x))
```

- `|x| < 1` 时输出有限值;
- `x = 1` 输出 `+inf`, `x = -1` 输出 `-inf`, 与数学定义一致 (由 ln(0) = -inf 自然得到, 无需特判);
- `x = 0` 输出 0。

## 目录结构

```
atanh/
├── README.md
├── build.sh                  # 编译脚本 (Linux + CANN)
├── config/
│   └── cfg.json              # 算子包配置 (算子名/各模块目录)
├── op_def/
│   └── atanh.cpp             # 算子定义 (输入输出/数据类型/shape/格式)
├── op_host/
│   ├── CMakeLists.txt
│   └── atanh_tiling.cpp      # 主机侧tiling: shape展平 -> block划分
├── op_kernel/
│   ├── CMakeLists.txt
│   └── atanh_kernel.cpp      # 设备侧AscendC kernel: GM->UB->计算->GM
└── test/
    └── reference_athanh.py   # numpy参考实现, 生成期望输出用于比对
```

## 实现说明

### tiling (op_host/atanh_tiling.cpp)
- ND 格式 4 维张量无特殊排布, 直接按元素总数 `N4*N3*N2*N1` 展平为一维;
- 按 `BLOCK_LEN = 32` 个 half (等于 AI Core 向量计算宽度) 划分为若干 block:
  - `blockCount = ceil(total / 32)`, `lastBlockLength` 记录末块实际长度, 避免越界读取;
- 每个 AI Core 按 block 串行处理 (简单可靠; 如需多核并行可在此基础上按 block 做 core 间切分)。

### kernel (op_kernel/atanh_kernel.cpp)

数据流:

```
GM(x) ──DataCopy──▶ UB xQueue
       ──Adds(+1) / Adds(-1)──▶ 1+x, 1-x
       ──ln──▶ ln(1+x), ln(1-x)
       ──Sub / Muls(0.5)──▶ atanh(x)
       ──DataCopy──▶ GM(y)
```

- 每 block 使用 5 个 UB 缓冲 (1 输入 + 4 计算), 每块 32 个 half (64B), UB 占用极小;
- 仅使用基础向量 API: `DataCopy / Adds / ln / Sub / Muls`, 兼容 CANN 8.x 各芯片。

## 编译

在安装了 CANN toolkit 的 Linux (昇腾) 机器上:

```bash
export CANN_PATH=/usr/local/Ascend/ascend-toolkit/latest   # 按实际路径修改
cd atanh
bash build.sh
```

产物:
- `build/libatanh_tiling.so` — 主机侧 tiling 库;
- `build/libatanh_kernel.so` — 设备侧 kernel 库。

> 说明: `AtanhOpTiling` 等类型由 CANN 算子编译流水线根据 op_def 自动生成;
> 如走官方算子包构建/注册流程, 直接使用本目录下的 op_def / op_host / op_kernel 即可。

## 结果验证

```bash
python test/reference_athanh.py --out ref.json
```

脚本生成 float16 输入与 numpy 期望输出 (4D shape, ND), 设备运行结果与之按元素对比, half 精度建议容差 `1e-2`。

## 注册使用 (可选)

将本目录作为自定义算子包注册 (如 `msop-mgr` 或所用版本的算子注册工具, 以对应 CANN 版本文档为准),
之后即可在 AICPU / 图任务中按 `Atanh` 名称调用, 输入输出均为 float16、4 维、ND。

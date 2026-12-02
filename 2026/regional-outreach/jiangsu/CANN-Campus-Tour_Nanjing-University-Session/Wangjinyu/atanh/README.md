# atanh 自定义算子（Ascend C）

基于 AscendC 框架开发的 `atanh`（反双曲正切）单算子工程：一个输入 `x`，一个输出 `y`，逐元素计算 `y = atanh(x)`。

## 算子规格

| 项目 | 说明 |
| ---- | ---- |
| 算子名称 | `atanh` |
| 输入 | 1 个：`x`，float16，ND 格式 |
| 输出 | 1 个：`y`，float16，ND 格式 |
| Shape | 4 维，`[N4, N3, N2, N1]` |
| 计算逻辑 | `y = 0.5 * ln((1 + x) / (1 - x))`（由内置 API `Atanh` 逐元素实现） |

## 目录结构

```
atanh/
├── CMakeLists.txt          # 工程编译配置（host + kernel 一起编译为算子动态库）
├── README.md               # 本说明文档
├── build.sh                # 一键编译脚本（依赖 ASCEND_HOME_PATH）
├── op_host/
│   ├── atanh_tiling.h      # tiling 数据结构定义（totalLength、tileNum）
│   └── atanh.cpp           # 算子 host 侧实现：输入输出定义、shape/dtype/format 校验、tiling 计算与算子注册
├── op_kernel/
│   └── atanh.cpp           # 算子 device 侧核函数：CopyIn -> Compute(Atanh) -> CopyOut，双缓冲流水
└── scripts/
    ├── gen_data.py         # 生成满足 tiling 约束的 float16 四维输入数据
    └── verify_result.py    # 用 numpy atanh 作为参考校验算子输出
```

## 实现说明

- **host 侧**（`op_host/atanh.cpp`）：
  - 注册算子 `Atanh`，输入/输出均声明为 float16 + ND；
  - TilingFunc 中校验输入为 4 维、dtype 为 float16、format 为 ND；
  - 按 8 个 AI Core（BLOCK_DIM）、每核 8 次循环（TILE_NUM）切分，将 `totalLength`、`tileNum` 下发给 kernel。
- **device 侧**（`op_kernel/atanh.cpp`）：
  - 核函数 `atanh` 通过 `GET_TILING_DATA` 解析 tiling，每个 AI Core 处理自己负责的数据段；
  - 使用 `VECIN`/`VECOUT` 队列 + 双缓冲（BUFFER_NUM=2），Compute 阶段调用 AscendC 高层 API `Atanh` 完成逐元素计算。

## shape 约束（重要）

tiling 采用固定切分：`BLOCK_DIM = 8`（核数）、`TILE_NUM = 8`（单核循环次数），因此

> 总元素数 `N4 × N3 × N2 × N1` 必须能被 `8 × 8 = 64` 整除。

示例（均满足约束）：

- `[4, 4, 4, 4]` → 64
- `[2, 8, 4, 4]` → 256
- `[3, 4, 4, 4]` → 192

不满足时 Tiling 阶段返回错误。数据取值要求 `|x| < 1`（`scripts/gen_data.py` 默认生成 `(-0.9, 0.9)` 区间），否则 atanh 结果为 NaN/Inf。

## 编译方法

```bash
# 依赖：已安装 CANN Toolkit；若未设置环境变量，默认取 /usr/local/Ascend/ascend-toolkit/latest
bash build.sh
```

编译产物为 `build/` 下的算子动态库 `libatanh.so`，可通过单算子调用接口加载运行。

## scripts 用法

```bash
# 1. 生成输入数据（默认 shape [4,4,4,4]，也可自定义满足整除约束的 4 维 shape）
python3 scripts/gen_data.py            # 或: python3 scripts/gen_data.py 2 8 4 4
#    输出: input/x.bin（float16 二进制）、input/shape.txt（shape 信息）

# 2. 将 input/x.bin 送入算子运行环境执行，得到输出 output/y.bin 后校验：
python3 scripts/verify_result.py
#    以 numpy.arctanh（float32 计算）为参考，容差 rtol=1e-2、atol=1e-3（float16 精度）
```

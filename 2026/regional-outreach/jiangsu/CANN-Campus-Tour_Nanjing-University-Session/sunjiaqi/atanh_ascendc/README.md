# atanh — AscendC 自定义算子

基于 AscendC（CANN）框架实现的 `atanh` 算子。

## 算子规格

| 项目 | 值 |
|---|---|
| 算子名称 | `atanh` |
| 输入 | `x`：float16，4 维 `[N4, N3, N2, N1]`，ND 格式 |
| 输出 | `y`：float16，4 维 `[N4, N3, N2, N1]`，ND 格式 |
| 计算 | `y = atanh(x) = 0.5 * (ln(1+x) - ln(1-x))`，逐元素 |
| 定义域 | `x ∈ (-1, 1)`；`x = +1/-1 → +inf/-inf`；`|x| > 1 → NaN`（与数学定义一致） |

## 目录结构

```
atanh_ascendc/
├── op_host/                        # 宿主机侧（CPU）代码
│   ├── atanh_tiling.h              # tiling 数据结构（CPU/NPU 两侧共享）
│   └── atanh_tiling.cpp            # tiling：4D ND 元素总数按 AICore 均分
├── op_kernel/                      # NPU 侧（AICore）kernel 代码
│   ├── atanh_ascendc.h             # 向量 atanh 计算块
│   └── atanh_ascendc.cpp           # kernel 入口 atanh_op
├── scripts/
│   └── clean.sh                    # 清理构建产物
├── build.sh                        # 构建入口：source CANN 环境 + cmake
├── CMakeLists.txt                  # CMake 构建配置（aarch64 交叉编译）
└── README.md
```

## 实现说明

### 数学公式选择

```
atanh(x) = 0.5 * ln((1+x)/(1-x))
         = 0.5 * (ln(1+x) - ln(1-x))     ← 实际采用
```

采用"双对数相减"形式的原因：

1. **避免向量除法**：`Div` 在向量核上是独立指令，耗时高于 `Sub`；
2. **float16 数值稳定**：`|x| → 1` 时中间量 `(1+x)/(1-x)` 会提前上溢/下溢，
   而 `ln(1+x)`、`ln(1-x)` 单独计算不会。

向量指令链（float16）：

```
Adds(plusOne, x, 1.0)   →  x + 1
Subs(minusOne, x, 1.0)  →  x - 1
Neg(minusOne, minusOne) →  1 - x
Ln(lnPlus, plusOne)     →  ln(1 + x)
Ln(lnMinus, minusOne)   →  ln(1 - x)
Sub(diff, lnPlus, lnMinus) → 差值
Muls(out, diff, 0.5)    →  0.5 * diff
```

### 数据流与 tiling

- ND 格式为行主序，逐元素算子只关心**总元素数** `N4*N3*N2*N1`；
- tiling 函数（`op_host/atanh_tiling.cpp`）将总元素数按 AICore 均分
  （余数分给前几个 core），每个 core 的 `blockDim = 128` 个 float16
  （256 字节，16 元素向量块的整数倍），尾数 `leftBlockLen < blockDim` 单独处理；
- kernel（`op_kernel/atanh_ascendc.cpp`）循环：
  `DataCopy(GM→UB)` → 向量计算 → `DataCopy(UB→GM)`。

### 精度预期

float16 尾数 11 bit，单步相对误差约 5e-4；`|x| ≤ 0.5` 时整条链路最大绝对误差
在 1e-3 量级；`|x| → 1` 时误差随结果（log 发散）放大，属 float16 的正常表现。

## 构建

在**已安装 CANN 工具包的 Linux 机器**上（Ascend NPU 开发机）：

```bash
cd atanh_ascendc
./build.sh                          # 默认 /usr/local/Ascend/ascend-toolkit/latest
# 或指定路径：
./build.sh /your/path/to/ascend-toolkit/latest

# 清理构建产物：
./scripts/clean.sh
```

产物为 `build/` 下的目标文件（`atanh_ascendc.cpp.o`、`atanh_tiling.cpp.o`）。

## 需要按你的 CANN 版本确认的点

1. **tiling 入口签名**：自定义算子的 tiling 函数签名由 CANN 根据算子定义
   自动生成，`op_host/atanh_tiling.cpp` 中用的是常见的逐元素形式
   `(tiling, inShape, inShapeLen, coreNum, coreIdx)`；若你的版本生成的
   封装参数不同（如传 `TensorDesc`），保持函数体逻辑不变、只改形参即可；
2. **kernel 入口名**：`atanh_op` 必须与算子注册配置中声明的 kernel 名一致；
3. **交叉编译器路径**：`CMakeLists.txt` 中
   `aarch64-linux-gnu` 子目录在不同 CANN 版本下可能不同，按实际安装调整；
4. **AscendC API 版本**：代码使用张量风格 API（`AllocTensor`/`DataCopy`/
   `Adds`/`Subs`/`Muls`/`Neg`/`Ln`/`Sub`，长度以元素计），对应 CANN 7.x/8.x
   的 `vector_tube.h`/`vector_tensor.h`；若使用较老版本的 `blk/blkSize/repeat`
   风格 API，计算逻辑需按该风格改写（公式不变）。

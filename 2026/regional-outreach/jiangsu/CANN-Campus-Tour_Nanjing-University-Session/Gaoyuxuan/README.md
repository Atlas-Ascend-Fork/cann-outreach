# gcd123 — GCD（最大公约数）自定义算子

基于 **AscendC 框架** 实现的 GCD 算子，用于求两个输入张量逐元素的最大公约数（Greatest Common Divisor）。

## 规格

| 项目 | 说明 |
|---|---|
| 算子名称 | `gcd123` |
| 功能 | 求最大公约数（逐元素） |
| 输入 | 2 个：`self`、`other` |
| 输出 | 1 个：`out` |
| Shape | 4 维，`[N4, N3, N2, N1]` |
| 数据类型 | `float16` |
| 数据格式 | `ND` |
| Broadcast | `self` 与 `other` 满足 Broadcast 关系；`out` 为二者 Broadcast 后的 Shape |

## 语义

对每个输出位置 `o`（按 4D 坐标展开）：

```
out[o] = gcd( |self[broadcast(o)]|, |other[broadcast(o)]| )
```

- 取绝对值后在整数域做欧几里得算法。
- 输入值先转 `int32`（float16 语义下取整），并钳位到 `[0, 1023]`（float16 最大有限整数精度范围）。
- `gcd(0, 0) = 0`，`gcd(0, n) = |n|`。

## 目录结构

```
gcd123/
├── op_host/
│   └── gcd123.cc          # 算子定义（Register）+ Tiling 函数（含 4D broadcast 校验）
├── op_kernel/
│   ├── gcd123.h           # 内核主入口（TPipe + TQue + Tiling）
│   ├── gcd123_t.h         # Gcd123T 模板封装
│   └── gcd123_ascendc_t.h # GCD 核心逻辑 + 4D broadcast 坐标映射
├── scripts/
│   ├── build.sh           # 一键编译入口（kernel + host）
│   └── build_kernel.sh    # 仅编译 op_kernel .so（ccec）
├── build.sh               # 编译入口（等价于 scripts/build.sh）
├── CMakeLists.txt         # CMake 占位（实际编译走 ccec）
├── operator/              # 早期开发阶段的旧目录结构（保留）
│   ├── README.md
│   └── ops/
│       ├── impl/ascendc/kernel/{gcd123.h, gcd123_t.h, gcd123_ascendc_t.h}
│       └── test/gcd123_ut.cpp
└── README.md
```

## 文件说明

### `op_kernel/gcd123_ascendc_t.h` — 核心逻辑
- `GCD123TilingData`：Tiling 参数结构（`selfShape` / `otherShape` / `outShape`，各 4 维）
- `GcdInt(a, b)`：整数域欧几里得 GCD，含绝对值与钳位（`[0, 1023]`）
- `GcdInputPos(outFlat, outShape, inShape)`：4D broadcast 坐标映射（输出扁平下标 → 输入扁平下标）
- `GcdAscendc`：TQue 逐块计算类，每块 32 元素，`BlockDim → Block → Commit → GetBlock → 计算 → SetBlockData → Commit`

### `op_kernel/gcd123_t.h` — 模板封装
- `Gcd123T`：封装 `GcdAscendc`，提供 `Init` / `Cal` 接口供内核主入口调用

### `op_kernel/gcd123.h` — 内核主入口
- `extern "C" __global__ __aicore__ void gcd123(...)`：CANN 自定义算子标准入口
- 通过 `TPipe::GetPipe` 获取流水线，`GetTilingData<GCD123TilingData>` 读取 Tiling 参数
- 三个 `TQue<QueProperty::WRITE>` 分别绑定 `self` / `other` / `out` 的 GM 地址
- `while(true) { op.Cal(); if (!Done) break; }` 循环直到所有队列完成

### `op_host/gcd123.cc` — 算子定义
- `Gcd123TilingFunc`：host 侧 Tiling 函数，负责 4D broadcast 校验（每个维度 `self/other` 相等或其中之一为 1，且 `out == max(self, other)`）并填充 `GCD123TilingData`
- `Register()`：声明 `self` / `other` / `out` 三个张量（`float16` / `ND` / 4D）及 AICore 执行函数指向 `op_kernel/gcd123.h`

## 编译与测试

### 纯逻辑 UT（本地 g++，无需 CANN）

```bash
g++ -std=c++17 -O2 operator/ops/test/gcd123_ut.cpp -o gcd123_ut && ./gcd123_ut
```

### NPU 侧编译（在 NPU 开发机 / 已配置 CANN 环境）

```bash
# 一键编译 kernel + host
bash build.sh

# 或仅编译 kernel .so
bash scripts/build_kernel.sh
```

编译产物：
- `build/gcd123_kernel.so` — AICore kernel（由 `ccec` 生成）
- `build/` 下的 host 插件（由 `opbgen` 生成，若可用）

## 限制

- 仅支持 `float16` / `ND` / 4 维
- GCD 值钳位到 `[0, 1023]`（float16 最大无符号有限整数精度）
- 每块 32 元素，超出则自动分块（`GCD_BLOCK = 32`）

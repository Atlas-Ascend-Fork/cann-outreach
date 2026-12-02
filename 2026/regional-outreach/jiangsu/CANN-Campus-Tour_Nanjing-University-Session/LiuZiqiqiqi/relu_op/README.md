# Relu 算子（Ascend C）

基于 **Ascend C** 框架开发的 Relu（线性整流）算子，计算公式：`y = max(0, x)`。

## 算子规格

| 项目 | 说明 |
| --- | --- |
| 算子名称 | Relu |
| 输入 / 输出 | 1 输入 `x`，1 输出 `y` |
| Shape | 4 维 `[N4, N3, N2, N1]`，输出与输入同 shape |
| 数据类型 | float16 |
| 数据格式 | ND |
| 开发框架 | Ascend C（AI Core Vector 编程） |
| 目标芯片 | ascend910 / ascend910b / ascend310p |

## 工程结构

```
relu_op/
├── build.sh                # 统一构建脚本（环境检查 + 构建 + 可选运行验证）
├── op_host/
│   ├── relu_def.cpp          # 算子原型定义与注册（OP_ADD）
│   ├── relu_infershape.cpp   # 形状推导（输出 shape = 输入 shape）
│   └── relu_tiling.cpp       # Tiling 实现（gert::TilingContext 风格）
├── op_kernel/
│   ├── relu.cpp              # 核函数实现（__global__ __aicore__）
│   └── relu_tiling_data.h    # Tiling 数据结构（host/kernel 共享）
├── kernel_direct_call/
│   ├── CMakeLists.txt        # 核函数直接调用验证工程
│   └── main.cpp              # 生成随机数据 → 调用核函数 → 与 CPU 参考比对
└── README.md
```

## 实现方案

### kernel 侧（op_kernel/relu.cpp）

1. **多核切分**：Tiling 将数据按 tile（2048 个 half = 4KB）切分为 `tileNum` 块；
   kernel 中每个 AI Core 负责 `ceil(tileNum / GetBlockNum())` 个连续 tile，
   tile 边界为 4KB 对齐，天然满足 `DataCopy` 的 32 字节对齐要求，无对齐损耗；
2. **双缓冲流水线**：经典 `CopyIn → Compute → CopyOut` 三段式，
   通过 `TPipe` 的双缓冲（`BUFFER_NUM = 2`）让 MTE1 搬入、向量计算、MTE2 搬出三者流水并行；
3. **计算指令**：`AscendC::Relu(dst, src, count)` 单目矢量指令逐元素计算，
   half 域下为精确运算（x > 0 取 x，否则取 0），无舍入误差；
4. **边界处理**：最后一个 tile 不足 2048 元素时按实际长度搬运与计算；
   数据量小于核数的核自动空转（不产生越界访问）。

### host 侧

- **relu_def.cpp**：通过 `OpDef` + `OP_ADD(Relu)` 注册算子原型，
  声明输入/输出均为 `float16`、`ND` 格式；
- **relu_infershape.cpp**：形状推导，输出 shape 直接复制输入 shape（4 维 `[N4, N3, N2, N1]`）；
- **relu_tiling.cpp**：
  - 校验输入 dtype 必须为 `float16`、shape 必须为 4 维；
  - `totalLength` = 4 维 shape 各维乘积；
  - `tileNum = ceil(totalLength / 2048)`；
  - `SetBlockDim`：启动核数取 AIV 核数（不超过 tile 数）；
  - workspace 大小 = 0。

### Tiling 数据结构

```cpp
typedef struct {
    uint32_t totalLength;  // 输入张量元素总数（4D shape 各维乘积）
    uint32_t tileNum;      // tile 总数（每 tile 2048 个元素）
} ReluTilingData;
```

## 构建与验证

> 以下命令均在 **安装了 CANN 的 Linux 主机**（Atlas 服务器 / 910 开发板配套主机）上执行。
> 本仓库编写环境无 CANN 工具链，代码按 CANN 8/9 的 Ascend C 标准 API 编写，
> 如与你的 CANN 小版本存在个别宏差异（例如日志宏），按编译器报错微调即可。

### 方式一：核函数直接调用验证（快速验证 kernel 正确性）

在工程根目录使用统一构建脚本（自动检查 CANN 环境、构建并可选运行）：

```bash
cd relu_op
./build.sh -r                                   # 构建并运行验证程序
./build.sh -c /usr/local/Ascend/ascend-toolkit/8.1.RC1 -r   # 指定 CANN 路径
```

等价的手动构建命令：

```bash
cd kernel_direct_call
mkdir -p build && cd build
cmake .. -DCANN_PATH=/usr/local/Ascend/ascend-toolkit/latest   # 按实际版本调整
make -j
./relu_main
```

预期输出：`[PASS] Relu kernel verified, total elements = 16384, all match.`
（测试 shape 为 `[2, 4, 32, 64]`，随机数据，NPU 结果与 CPU 参考精确比对。）

### 方式二：完整算子工程（图模式 / acl 调用）

将 `op_host/`、`op_kernel/` 拷贝进算子工程目录（CANN 9 开源仓算子工程结构或
CANN 8 的 msopgen 生成工程），按工程自带脚本构建：

```bash
# 示例：CANN 9 开源仓结构
cp -r op_host/*  <算子工程>/<op_name>/op_host/
cp -r op_kernel/* <算子工程>/<op_name>/op_kernel/
cd <算子工程> && bash build.sh
```

构建产物为算子库 `.so`（含 Tiling + kernel），随后可通过计算图或 acl 接口
调用 `Relu` 算子（输入输出均为 float16 ND 4 维张量）。

## 关键 API 一览

| 类别 | API | 说明 |
| --- | --- | --- |
| 原型注册 | `OP_ADD(Relu)` / `OpDef` | 算子原型注册 |
| 形状推导 | `IMPL_OP_INFERSHAPE` / `gert::InferShapeContext` | 图模式 shape 推导 |
| Tiling | `IMPL_OP_OPTILING` / `gert::TilingContext` / `SetBlockDim` | host 侧切分策略 |
| Tiling 传递 | `REGISTER_TILING_DEFAULT` / `GET_TILING_DATA` | TilingData 经 GM 传入 kernel |
| 流水线 | `TPipe` / `TQue` / `pipe.InitBuffer` | UB 空间管理与队列 |
| 数据搬运 | `DataCopy` / `GlobalTensor::SetGlobalBuffer` | GM ↔ UB |
| 计算 | `AscendC::Relu(dst, src, count)` | 半精度单目矢量指令 |
| 多核 | `GetBlockIdx()` / `GetBlockNum()` | 核索引 / 核数 |

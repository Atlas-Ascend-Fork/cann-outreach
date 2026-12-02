# Gcd123 算子（AscendC）

基于 AscendC 框架开发的逐元素最大公约数（GCD）算子，支持 4D 广播。

## 算子规格

| 项目 | 规格 |
|------|------|
| 算子名称 | `gcd123`（内核函数名）/ `Gcd123`（算子名） |
| 功能 | 求最大公约数 |
| 输入 | `self`、`other`（2 个输入） |
| 输出 | `out`（1 个输出） |
| 形状 | 4D，如 `[N4, N3, N2, N1]`（行主序 / ND） |
| 数据类型 | `float16`（输入、输出一致） |
| 数据格式 | `ND` |
| Broadcast | `self` 与 `other` 逐维相等或为 1；`out` 形状 = `broadcast(self, other)` |
| 开发框架 | AscendC（CANN 自定义算子流程） |

## 计算语义

GCD 是整数运算，而算子数据类型为 float16，约定如下：

1. float16 输入**截断**为 int32（`static_cast<int32_t>(float)`）；
2. 取**绝对值**后做欧几里得辗转相除；
3. 边界约定：`gcd(0, 0) = 0`，`gcd(0, x) = |x|`；
4. 结果转回 float16。float16 值域 `[-65504, 65504]`，截断与回转均无溢出。

## 广播索引映射

设 `self [s4,s3,s2,s1]`、`other [t4,t3,t2,t1]`、`out [o4,o3,o2,o1]`，
其中 `o_k = (x_k == 1) ? y_k : x_k`。输出行 `r` 编码坐标
`(d4, d3, d2) = (r/(o3·o2), (r/o2) % o3, r % o2)`，行内偏移 `i` 编码 `d1`：

```
out[r·o1 + i] = gcd( self [ (d4%s4)·s3·s2 + (d3%s3)·s2 + (d2%s2) ]·s1 + (i%s1) ],
                     other[ 同理，用 t 形状 ] )
```

广播维（尺寸为 1）上索引恒为 0。

## 内核设计（op_kernel/gcd123.cpp）

```
GM(self/other/out) ──CopyIn──▶ UB ──标量 GCD 循环──▶ UB ──CopyOut──▶ GM(out)
```

- **多核并行**：按输出行划分，第 `coreIdx` 个 AICore 处理行
  `coreIdx, coreIdx+coreNum, ...`（`GetBlockIdx()`/`GetBlockNum()`）。
- **行内分块**：每块 `CHUNK = 16384` 个 fp16 元素（3 个 UB 缓冲共 96KB，
  适配 128KB/256KB UB）；`o1` 较大时自动多块。
- **广播友好**：广播规则保证输入行最内维要么与 `o1` 相等（连续区段，整体
  `CopyIn`），要么为 1（只搬 1 个元素并在计算时复用），因此数据搬运全部
  走向量化 `CopyIn`/`CopyOut`。
- **标量计算**：GCD 循环次数依赖数据，无法向量化，在 AICore 标量通路逐
  元素计算（`Gcd32`），转换经 `float16 → float → int32`。
- **内核参数**：除 3 个张量 GM 地址外，另含 12 个 int32 形状参数
  （`s4..o1`），由 GE 按算子定义 `op_host/gcd123.json` 中 `kernel.arg_list`
  的 `source` 描述从张量形状自动填充。

## 目录结构

```
gcd123/
├── op_host/
│   ├── CMakeLists.txt
│   ├── gcd123.h            # CustomOperator 声明
│   ├── gcd123.cc           # InferShape（4D 广播）+ InferDataType（float16）+ 注册
│   └── gcd123.json         # 算子定义：2 入 1 出 / float16 / ND / 4D / 广播约束 / 内核参数
├── op_kernel/
│   ├── CMakeLists.txt      # ccec 编译 AscendC 内核
│   └── gcd123.cpp          # AscendC 内核（行并行 + 分块 + 广播映射 + Gcd32）
├── scripts/
│   └── package.sh          # 算子打包脚本（组装自定义算子包）
├── build.sh                # 一键构建（需 CANN 环境）
├── CMakeLists.txt          # 工程顶层
└── README.md               # 设计文档
```

## 构建（需 CANN + NPU 环境）

```bash
source <CANN安装目录>/set_env.sh
cd gcd123
./build.sh               # 构建：build/gcd123.o + build/libgcd123_op_host.so
bash scripts/package.sh  # 打包：组装自定义算子包到 gcd123_ops/
```

产物按 CANN 自定义算子打包规范形成算子包（`op_host/` + `op_kernel/`），
并注册到所用框架（MindSpore / torch-npu）后即可调用。

## 环境说明

本代码在 Windows 环境编写，该环境无 CANN 工具链与 NPU，
**内核未做编译验证**。以下部分以 CANN 8.x GE 自定义算子流程为准，
接入时请按所用版本校准（代码中均有注释标注）：

1. `op_host/gcd123.cc` 的算子注册宏（`REGISTER_OPERATOR`）与
   `Shape`/`TensorShape` API 名称；
2. `op_kernel/CMakeLists.txt` 中 `ccec` 的编译参数；
3. `op_host/gcd123.json` 的字段名（以安装目录下自定义算子示例为准）。

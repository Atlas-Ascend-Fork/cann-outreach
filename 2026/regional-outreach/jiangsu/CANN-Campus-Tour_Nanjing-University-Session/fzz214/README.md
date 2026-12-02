# gcd123 算子（Ascend C）

求最大公约数（GCD）的自定义算子，基于 AscendC 框架开发。

## 算子规格

| 项目 | 说明 |
| ---- | ---- |
| 算子名称 | gcd123（Op 类型：`Gcd123`） |
| 输入 | `self`、`other`（2 个输入） |
| 输出 | `out`（1 个输出） |
| Shape | 4 维（如 `[N4, N3, N2, N1]`），`out` = `self` 与 `other` 广播后的 shape |
| 数据类型 | float16 |
| 数据格式 | ND |

## 语义说明

- 对应元素按欧几里得算法求最大公约数：`out[i] = gcd(self[i], other[i])`。
- float16 输入会先取绝对值并截断为整数（fp16 精度范围内）参与运算，结果以 float16 输出。
- 特殊值：`gcd(x, 0) = |x|`，`gcd(0, 0) = 0`；负数输入取绝对值后计算。

## 广播规则

`self` 与 `other` 的 shape 需满足 4 维右对齐广播关系（某维为 1 或维度相同），`out` 的
shape 为二者逐维取大后的广播 shape。Kernel 内部通过 tiling 传入的广播步长定位每个输出
元素在两个输入中的位置，因此任意满足广播关系的输入组合均可正确处理。

## 目录结构

```
gcd123/
├── gcd123.json            # 算子信息（2 输入 1 输出，fp16 / ND）
├── CMakeLists.txt         # 编译脚本（配合 CANN 样例 cmake 模块）
├── op_host/
│   ├── gcd123_tiling.h    # tiling 数据结构（广播 shape、步长、元素总数）
│   └── gcd123.cpp         # InferShape（广播校验）+ Tiling + IMPL_OP 注册
└── op_kernel/
    └── gcd123.cpp         # AscendC kernel：多核拆分 + 欧几里得 GCD
```

## 编译与部署

推荐使用 `msopgen` 生成完整工程（CANN 自定义算子标准流程）：

```bash
# 1. 基于算子信息 json 生成工程
msopgen gen -i gcd123.json -f ai_core -c {产品形态，如 Ascend910B} -out ./gcd123_project

# 2. 将本目录 op_host / op_kernel 下的源码拷贝到生成工程的对应目录
cp op_host/*.cpp op_host/*.h  {生成工程}/op_host/
cp op_kernel/*.cpp            {生成工程}/op_kernel/

# 3. 编译部署
cd {生成工程}
bash build.sh
```

也可以直接使用本目录 CMakeLists.txt 编译（依赖 CANN 包内提供的 `ascendc_library` cmake
模块，路径通过 `-DASCEND_CANN_PACKAGE_PATH=...` 指定）。

## 验证要点

- 4 维广播：如 `self [2,1,3,4]` + `other [1,5,3,1]` → `out [2,5,3,4]`。
- 边界：任一输入为 0 时返回另一输入的绝对值；两者均为 0 时返回 0。
- 负数输入取绝对值后计算。

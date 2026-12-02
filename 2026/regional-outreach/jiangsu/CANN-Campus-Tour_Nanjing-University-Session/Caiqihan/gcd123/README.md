# Gcd123 算子

基于 Ascend C 开发的自定义算子，算子类型为 `Gcd123`，核函数名为 `gcd123`，实现两个输入张量的逐元素最大公约数计算。

## 功能说明

- 输入：`self`、`other`，均为 4 维 `float16` 张量，数据格式为 ND。
- 输出：`out`，`float16`，ND，形状为 `self` 与 `other` 广播后的形状。
- 广播规则与常规逐元素算子一致：从最后一维开始对齐，维度相等或其中一个为 1 时可以广播，输出维度取两者较大值。
- 计算规则：由于 `float16` 为浮点类型，算子先将输入按整数值解释（取绝对值后做欧几里得算法），再将结果转换回 `float16`。非整数输入按 C++ 整型转换规则截断，符号不参与结果，返回非负最大公约数。

数学表达：

```
out[i] = gcd(|int(self_broadcast[i])|, |int(other_broadcast[i])|)
```

## 适用环境

- CANN 开发环境（安装 `msopgen`、`cmake` 及 Ascend C 工具链）。
- 支持 Ascend C 的昇腾 AI 处理器，工程默认配置为 `ascend910b`，默认 SoC 为 `Ascend910B1`。
- Python 3 与 NumPy（仅数据生成和精度校验脚本需要）。

## 目录结构

```
gcd123/
├── op_host/
│   ├── CMakeLists.txt
│   ├── gcd123.cpp            # 算子原型注册、InferShape/InferDataType、Tiling
│   └── gcd123_tiling.h       # Tiling 数据结构
├── op_kernel/
│   ├── CMakeLists.txt
│   └── gcd123.cpp            # Ascend C 核函数
├── scripts/
│   ├── gcd123.json           # msopgen 算子原型配置
│   ├── gen_data.py           # 生成 float16 输入与 golden 数据
│   └── verify_result.py      # 精度校验
├── build.sh
├── CMakeLists.txt
└── README.md
```

## 编译

在算子工程根目录执行：

```bash
bash build.sh
```

如需指定其他芯片型号：

```bash
bash build.sh -v Ascend910B2
```

脚本会先使用 `scripts/gcd123.json` 通过 `msopgen` 生成框架工程，再将本目录中的 Host 与 Kernel 实现拷贝进去并编译。编译产物位于 `build_out/`，不属于提交内容。

## 验证

生成测试数据（默认 `self=[2,3,1,4]`，`other=[1,3,5,1]`，广播后 `out=[2,3,5,4]`）：

```bash
python3 scripts/gen_data.py
```

部署算子并以 aclnn 接口调用，将输出按 `float16` 保存到 `scripts/output.bin` 后执行：

```bash
python3 scripts/verify_result.py
```

脚本会输出元素个数、最大误差，以及 `test pass` 或失败信息。

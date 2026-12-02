# gcd123 自定义算子（Ascend C）

基于 **Ascend C 编程框架**开发的最大公约数（GCD）自定义算子：对两个满足 broadcast 关系的 4 维 ND 张量逐元素求最大公约数。

## 1. 算子功能

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `gcd123` |
| 输入 | `self`（float16，ND）、`other`（float16，ND），共 2 个输入 |
| 输出 | `out`（float16，ND），共 1 个输出 |
| Shape | 均为 4 维，形如 `[N4, N3, N2, N1]` |
| shape 约束 | `self` 与 `other` 逐维满足 broadcast 关系（相等或其一为 1）；`out` 的 shape 为二者 broadcast 后的 shape |
| 数据类型 | `float16` |
| 数据格式 | `ND` |

**计算语义**（整数域 GCD，欧几里得辗转相除）：

```
out[i] = gcd(round(|self[i]|), round(|other[i]|))
gcd(a, 0) = |a|,  gcd(0, 0) = 0,  负值按绝对值处理
```

> GCD 定义在整数域上。当输入为 |x| ≤ 2048 范围内的整数（float16 可精确表示）时结果精确；非整数输入先截断为整数再计算。

## 2. 目录结构

```
gcd123/
├── op_host/
│   ├── gcd123_tiling.h       # TilingData 定义（host / kernel 共用）
│   ├── gcd123.cpp            # 算子注册 OpDef + broadcast shape 推导 + TilingFunc
│   └── CMakeLists.txt
├── op_kernel/
│   ├── gcd123.cpp            # Ascend C 核函数：broadcast 索引映射 + 欧几里得 GCD
│   └── CMakeLists.txt
├── scripts/
│   ├── gen_data.py           # 测试数据生成（7 组内置 broadcast 用例）
│   └── verify_result.py      # 算子输出与黄金结果比对
├── build.sh                  # 构建入口
├── CMakeLists.txt            # 工程顶层构建配置
└── README.md
```

## 3. 适用环境

- Linux（aarch64 或 x86_64）+ CANN Toolkit 8.0.RC2 及以上，已 `source setenv.bash`；
- 编译机需安装 cmake ≥ 3.16、g++（支持 C++17）、python3、numpy；
- 运行验证需要昇腾 AI 处理器（如 Atlas 800I A2 / Ascend 910B 系列）；
- 仅生成工程、不编译运行时，Windows/macOS 上查看代码不受上述限制。

## 4. 编译命令

```bash
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
source ${ASCEND_TOOLKIT_HOME}/bin/setenv.bash

cd gcd123
bash build.sh ascend910b4        # 按实际芯片型号替换，如 ascend910b / ascend310p
```

产物为 `build_out/package_out/custom_opp_<os>_<arch>.tar.gz`，内含标准 OPP vendors 目录布局
（`packages/vendors/customize/...`）。部署时解包并复制到算子库：

```bash
tar -xzf custom_opp_*.tar.gz
# 将 packages/vendors/customize 复制到 ${ASCEND_OPP_PATH}/vendors/ 下（或安装包对应路径）
```

## 5. 验证方法

### 5.1 生成测试数据与黄金输出

```bash
python3 scripts/gen_data.py                    # 全部 7 组内置用例，输出到 ./test_data
python3 scripts/gen_data.py --case 1           # 只生成 case1
python3 scripts/gen_data.py --self 1,3,4,1 --other 2,1,4,8 --outdir ./my_case
```

内置用例覆盖：双端 broadcast、shape 完全一致、标量 broadcast、混合 broadcast、N1 非 16 对齐等形态。

### 5.2 运行算子并比对

通过 aclnn 接口或 msOpST 之类框架拉起算子后，把实际输出保存为 `out.bin`（float16 二进制），执行：

```bash
python3 scripts/verify_result.py --outdir ./my_case
# 或
python3 scripts/verify_result.py --out <算子输出>/out.bin --golden ./test_data/case1/golden.bin
```

全部元素一致时打印 `[verify] PASS`，否则打印不匹配元素数与最大误差并以非零码退出。

## 6. 实现要点

- **Host 侧**：`InferShape` 逐维校验 broadcast 关系并推导 `out` shape（不足 4 维左侧补 1）；`TilingFunc` 将三个 4 维 shape 与元素个数下发，输出展平后按 `min(8, totalLength)` 分核。
- **Kernel 侧**：输出线性下标拆为 4 维坐标，输入维 size==1 时坐标折叠为 0（broadcast），乘有效 stride 得输入偏移；float16 转 int64 后做欧几里得辗转相除，结果写回 float16。
- **正确性优先**：Kernel 采用逐元素标量 GM 访问，对所有 broadcast 形态均正确；如需极致性能可在此基础上改为 UB 分块流水。

## 7. 限制说明

- 输入建议使用整数语义（|x| ≤ 2048 时 float16 精确表示，结果精确）；
- Tiling 暂不支持 -1（动态）维；
- 本工程交付时仅完成代码层实现，尚未在真实 NPU 环境编译运行。

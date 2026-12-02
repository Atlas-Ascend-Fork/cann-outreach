# gcd123 算子工程（Ascend C / CANN 自定义算子）

基于 **Ascend C 编程框架**实现的 4 维 broadcast 最大公约数（GCD）自定义算子。

## 1. 算子功能与规格

对两路输入逐元素求最大公约数：`out = gcd(self, other)`，其中

```
gcd(a, b) = |a|                若 b == 0
          = gcd(b, a mod b)    若 b != 0
gcd(0, 0) = 0
```

| 项目 | 说明 |
| --- | --- |
| 算子类型（OpType） | `Gcd123` |
| 核函数名 | `gcd123_custom` |
| 输入 | `self`（fp16，ND）、`other`（fp16，ND），共 2 个输入 |
| 输出 | `out`（fp16，ND），共 1 个输出 |
| 维数 | 4 维，shape 形如 `[N4, N3, N2, N1]` |
| shape 约束 | `self` 与 `other` 满足 broadcast 关系；`out` 的 shape 为二者 broadcast 后的 shape |
| 数据类型 | `float16`（fp16） |
| 数据格式 | `ND` |

> 说明：GCD 定义在整数域上，本算子按要求使用 fp16 存储。对 **|x| ≤ 2048 的整数输入**（fp16 可精确表示的整数范围）结果精确；非整数或超范围输入按浮点精度近似。

## 2. 目录结构

```
gcd123/
├── op_host/                     # host 侧实现与 tiling 文件
│   ├── gcd123_tiling.h          #   Tiling 数据结构定义（host / kernel 共用）
│   └── gcd123.cpp               #   算子原型注册 + broadcast shape 推导 + Tiling 计算
├── op_kernel/                   # kernel 侧实现
│   └── gcd123.cpp               #   Ascend C 核函数（broadcast 搬运 + 矢量 GCD）
├── scripts/                     # 辅助与测试/验证脚本
│   ├── gen_data.py              #   生成输入与黄金输出数据（7 组内置用例）
│   └── verify_result.py         #   算子输出与黄金数据比对
├── build.sh                     # 构建入口
├── CMakeLists.txt               # 构建配置
└── README.md
```

## 3. 适用环境

- CANN 8.0 及以上（`ascend-toolkit` 开发套件），编译前已执行 `source set_env.sh`；
- 编译机安装 cmake ≥ 3.16、Python 3（验证脚本需 numpy）；
- NPU 模式：Atlas 800I A2（Ascend 910B）等昇腾 AI 处理器；
- CPU 模式（`RUN_MODE=cpu`）：x86 Linux 上安装 CANN 开发套件即可，无需 NPU 硬件。

## 4. 编译命令

```bash
# 已 source CANN 环境变量后，在工程根目录执行：
bash build.sh                    # 默认目标芯片 Ascend910B1
bash build.sh Ascend910B1        # 显式指定 SoC 型号
RUN_MODE=cpu bash build.sh       # CPU 仿真调试模式（无 NPU 卡时）
```

也可手动执行（等价于 build.sh 的内容）：

```bash
mkdir -p build_out && cd build_out
cmake .. -DRUN_MODE=npu -DSOC_VERSION=Ascend910B1 \
         -DASCEND_CANN_PACKAGE_PATH=${ASCEND_HOME_PATH}
cmake --build . -j$(nproc)
```

构建产物输出在 `build_out/`（`build_out/` 为编译临时目录，不属于交付内容）。

## 5. 验证方法

### 5.1 生成测试数据（脚本位于 scripts/）

```bash
python3 scripts/gen_data.py                                   # 全部 7 组内置用例
python3 scripts/gen_data.py --case 1                          # 只生成 case1
python3 scripts/gen_data.py --self 1,3,4,1 --other 2,1,4,8 \
                          --outdir ./test_data/custom          # 自定义 shape
```

每组用例生成 `self.bin` / `other.bin` / `golden.bin`（fp16）与 `shape_info.txt`。
内置用例覆盖：双端 broadcast、shape 完全一致、N1 超过单块上限（2048）的长行、
标量 broadcast、多维混合 broadcast、N1 非 16 对齐等路径。

### 5.2 运行算子

按接入方式二选一：

- **算子工程（aclnn）方式**：用 msopgen 以本工程的算子原型生成标准工程后，
  用本工程 `op_host/`、`op_kernel/` 下的实现覆盖同名文件，经 `build.sh` 编译、
  安装算子包后，在端到端推理或单算子调用中拉起 `Gcd123`；
- **直接调用（Kernel Launch）方式**：参考 `CMakeLists.txt` 中
  `ascendc_library` 编译出的核函数 `gcd123_custom`，通过 aclrt/AclRT
  直接分配输入输出内存、下发 tiling 并拉起核函数。

### 5.3 结果比对

算子输出写为 `out.bin`（fp16）后：

```bash
python3 scripts/verify_result.py --outdir ./test_data/case1    # 目录模式
python3 scripts/verify_result.py --out ./out.bin --golden ./test_data/golden.bin
```

输出 `[verify] PASS: N elements, all match golden` 即验证通过。

## 6. 实现要点

- **Broadcast 规则**：4 维逐维比较，相等取该值、一方为 1 取另一方，否则报错
  （InferShape 与 Tiling 均校验）。host 侧为每个输入计算**有效 stride**：
  被广播的维 stride 置 0，其余维使用自身连续排布的 stride，kernel 侧按
  `输入偏移 = 坐标点乘有效 stride` 直接寻址，无需 Gather。
- **多核切分**：输出按"行"（最内维 N1 个连续元素）划分，`blockDim = min(8, N4*N3*N2)`，
  每核处理 `coreRows` 行；行内再按 ≤2048 元素的块做矢量搬运与计算，UB 占用恒定。
- **矢量 GCD**：固定 64 次迭代的欧几里得算法（无数据相关分支，利于矢量流水）：
  1. `safeB = (b==0) ? 1 : b`（Compare + Select 掩码，避免除零）；
  2. `q = trunc(a / safeB)`（Div 后 Cast 到 int32 截断再转回 half）；
  3. `r = a - b*q`，修正到 `[0, b)`：`r<0` 时 `+b`，`r≥b` 时 `-b`；
  4. `(a, b) ← (b==0 ? a : b, b==0 ? 0 : r)`。
  收敛后 `a` 即结果；`gcd(a,0)=|a|`、`gcd(0,0)=0` 由掩码路径保证。

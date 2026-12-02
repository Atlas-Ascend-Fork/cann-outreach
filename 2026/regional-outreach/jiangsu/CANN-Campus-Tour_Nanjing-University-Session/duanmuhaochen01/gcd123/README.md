# gcd123 自定义算子（AscendC）

基于 **AscendC** 框架开发的自定义算子 **gcd123**：对两个 4 维 ND 张量按 broadcast 逐元素求**最大公约数（GCD）**。

## 算子规格

| 项 | 说明 |
|---|---|
| 算子名称 | `gcd123`（注册名 `Gcd123`，核函数名 `gcd123`） |
| 输入 | `self`（REQUIRED）、`other`（REQUIRED） |
| 输出 | `out`（REQUIRED） |
| Shape | 均为 4 维 `[N4, N3, N2, N1]`；`self` 与 `other` 需满足标准 broadcast 关系，`out` 的 shape 即二者 broadcast 的结果 |
| 数据类型 | `float16`（`DT_FLOAT16`） |
| 数据格式 | `ND` |
| 计算单元 | `AscendAI`（AICore） |

## 计算语义

```
out[i] = gcd( |round(self[i])|, |round(other[i])| )
```

- GCD 是整数运算：float16 值先四舍五入（0.5 向远离零方向）到整数、取绝对值，再做**欧几里得辗转相除**，结果以 float16 写回。
- **零值**自然处理：`gcd(0, a) == gcd(a, 0) == |a|`，`gcd(0, 0) == 0`。
- **特殊值**：`NaN` 输入按 `0` 处理；`±Inf` 截断到 float16 最大值 `65504`。
- **broadcast**：与 PyTorch 规则一致——逐维比较，两维相等则保留，其一为 1 则取另一维，否则不可广播（`InferShape` 返回失败）。

## 适用环境

- **OS**：Linux（x86_64 / aarch64）
- **工具包**：CANN Toolkit（AscendC 开发包，需含 `opbuild` 工具与 `ccec_compiler` 交叉编译器）
- **硬件 / SoC**：Atlas 系列昇腾处理器，支持 `ascend910` / `ascend910b` / `ascend310p` / `ascend310b`（构建时用 `-DSOC_VERSION` 指定具体型号，如 `ascend910b1`）

> 说明：本工程**已完整交付源码与构建/验证脚本**；按题目要求，未在真实 NPU 上执行编译、运行或测试。

## 目录结构

```
gcd123/
├── build.sh                  # 构建入口
├── CMakeLists.txt            # 顶层构建配置（自包含：opbuild + ccec_compiler + 打包）
├── README.md
├── op_host/                  # Host 侧实现
│   ├── gcd123.cpp            # OpDef 注册 + InferShape(broadcast) + InferDataType + TilingFunc
│   └── gcd123_tiling.h       # TilingData 定义（host / kernel 共用）
├── op_kernel/                # Kernel 侧实现
│   └── gcd123.cpp            # 多核切分 + broadcast 索引映射 + 欧几里得 GCD
└── scripts/                  # 辅助与验证脚本
    ├── gen_data.py           # 生成测试数据 + 黄金输出（numpy 参考）
    ├── verify_result.py      # 校验算子输出 vs 黄金输出
    └── run_test.sh           # 构建 + 造数 + 校验 一键编排
```

## 关键设计

### broadcast 处理
- Host 侧 `InferShape` 逐维校验并计算 broadcast 输出 shape，不可广播时返回 `GRAPH_FAILED`。
- Tiling 把 `self` / `other` / `out` 三个 4D shape 全部下发；Kernel 侧将输出线性下标拆成 4 维下标 `(i4, i3, i2, i1)`，某输入维为 1 时该维下标折叠为 0，直接得到 `self` / `other` 的线性偏移，从而以纯标量 GM 访问覆盖所有 broadcast 形状。

### 多核切分与 64B 对齐
- 输出按线性下标均匀切分到各 AICore（`GetBlockNum` / `GetBlockIdx`）。
- GM 标量写（`GlobalTensor::SetValue`）经 64 字节 DataCache 行回写，不同核写同一 CacheLine 会互相覆盖脏行，因此每个核的输出区间按 32 个 float16（64B）对齐。
- 逻辑核数 `BLOCK_DIM`（`op_host/gcd123.cpp`）默认 20，可按目标平台物理核数调整。

### 性能说明
当前 Kernel 采用逐元素标量 GM 访问，正确性对所有 broadcast 形状成立、实现最简单。大张量场景可在不改变 tiling 约定的前提下改为 UB 流水线（`DataCopy` 搬块到 UB、UB 内计算、再搬回），可显著提升吞吐。

## 编译

在装有 CANN Toolkit 的 Linux 环境中：

```bash
# 1. 进入 CANN 环境
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
source ${ASCEND_TOOLKIT_HOME}/bin/setenv.bash

# 2. 构建（默认 SoC：ascend910b1）
cd gcd123
./build.sh                    # 或指定 SoC：./build.sh ascend310p3

# 3. 构建产物
#    build/output/packages/vendors/gcd123/   （可安装的算子包目录树）
```

## 部署

```bash
# 方式一：构建时一键安装到 CANN opp/vendors
./build.sh ascend910b1 --deploy

# 方式二：手动拷贝
cp -r build/output/packages/vendors/gcd123 ${ASCEND_TOOLKIT_HOME}/opp/vendors/
```

安装后算子以 `gcd123` 名称可用（aclnn 接口 `aclnnGcd123`）。

## 验证

验证脚本统一位于 `scripts/`：

```bash
# 一键：构建 + 造数 + 校验（缺 out.bin 的用例会跳过并提示）
bash scripts/run_test.sh [soc_version]

# 分步执行：
python3 scripts/gen_data.py --outdir ./test_data          # 生成各用例 self/other/golden
#   —— 在 NPU 上运行已部署算子得到各用例 out.bin ——
python3 scripts/verify_result.py --outdir ./test_data/case1   # 对比 out.bin 与 golden.bin
```

内置 7 组用例覆盖：同 shape、标量广播、逐维广播、互补广播、0 值边界、N1 非 32 对齐、大张量多核切分。数据取 `0~200` 的 fp16 精确整数，`golden` 由 numpy 参考实现按上述语义逐元素计算；算子输出逐元素比对一致即 `PASS`。

## 备注

- 本工程根目录仅含 `op_host/`、`op_kernel/`、`scripts/`、`build.sh`、`CMakeLists.txt`、`README.md` 六项；不含 Git 元数据、缓存、编译产物、日志或压缩包。
- 未执行 `git init`。
- 交付内容为源码与脚本，编译/运行/测试请在目标昇腾环境自行进行。

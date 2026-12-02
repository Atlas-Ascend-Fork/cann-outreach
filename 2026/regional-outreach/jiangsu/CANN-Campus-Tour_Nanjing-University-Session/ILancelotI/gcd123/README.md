# gcd123 · AscendC 求最大公约数算子

`gcd123` 对两个 float16、ND 格式、4 维张量按广播规则逐元素求最大公约数：

```
out = gcd(self, other)
```

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `gcd123`（OpType `Gcd123`） |
| 输入 | `self`、`other`，float16，ND，4 维，如 `[N4, N3, N2, N1]` |
| 输出 | `out`，float16，ND，形状为 `broadcast(self, other)` |
| 广播规则 | 与 numpy 一致，按尾部对齐；每一维满足 `self == other` 或其中之一为 1 |
| 开发框架 | Ascend C（CANN 自定义算子工程） |

## 数值语义

GCD 是整数运算，而题目规定的张量类型是 float16，因此本算子显式定义如下契约（`op_kernel/gcd123.cpp`、`scripts/verify_gcd123.py` 与 README 保持一致）：

* 输入先取绝对值、再向零截断，即 `gcd(|trunc(x)|, |trunc(y)|)`；这样负数、小数输入也有确定结果，不报错；
* `gcd(a, 0) = gcd(0, a) = |a|`，`gcd(0, 0) = 0`；
* float16 能精确表示的整数上限是 2048；在 (2048, 65504] 区间内只能表示偶数。两者都在 fp32 中精确可表示（< 2^24），算子内部全程用 fp32 计算，结果再按 round-to-nearest-even 转回 float16，可被 float16 精确表示的结果不会损失精度。

## 目录结构

```
gcd123/
├── op_host/
│   ├── gcd123.cpp            # 算子原型、Shape/Dtype 推导、TilingFunc
│   └── gcd123_tiling.h       # TilingData 定义与注册
├── op_kernel/
│   └── gcd123.cpp            # Kernel：广播映射 + 向量化 GCD
├── scripts/
│   └── verify_gcd123.py      # Host 侧验证：广播映射与欧几里得算法对拍
├── build.sh                  # 构建入口
├── CMakeLists.txt            # 构建配置
└── README.md
```

## 实现要点

### 1. 把广播降成“外循环 × 内段”

Tiling 阶段对两个输入分别求出**尾部最长连续段** `run[p]`：从最后一维向前，只要该输入的维度与输出相同就计入，遇到广播维（=1）即停止。取 `inner = min(run0, run1)`，则：

* 输出被划分为 `outerCount = total / inner` 个块，块内 `inner` 个元素在两个输入侧都严格连续，一次 `DataCopyPad` 即可搬入；
* 块与块之间，两个输入各自的起始偏移由 `SrcOffset()` 按前导维的 stride 计算，广播维的 stride 为 0，因此天然复用同一个元素；
* `inner` 总是尾部若干维的乘积，必然整除总元素数。

### 2. 分核按“段”而不是按“块”

等 shape（不发生广播）时 `inner` 等于整个张量、只有 1 个块，若按块分核则只有一个核干活。因此 tiling 把每个块再按 UB 容量切成 `chunkElems` 个**段**，所有段（`outerCount × segsPerBlock`）在核间均分，任何形状都能铺满 AI Core。

### 3. 无分支的向量化欧几里得

AI Core 没有整数取模指令，也没有现成的 GCD 高阶 API，kernel 在 fp32 域上做欧几里得迭代：

```
while b > 0:  (a, b) = (b, a - floor(a / b) * b)
```

写成固定 32 次的向量循环，每条向量指令对所有 lane 同时生效：

| 步骤 | 指令 |
| --- | --- |
| 避免除零 | `Maxs(safe, b, 1.0f)` |
| 判断 lane 是否已收敛 | `CompareScalar(mask, b, 0, GT)` |
| 除法 / 取整 | `Div` + `Cast(..., CAST_FLOOR)` |
| 求余 | `Mul` + `Sub` |
| 收敛的 lane 保持不动 | 两个 `Select` |

输入先 `Cast` 到 fp32 并取 `Abs`。fp16 整数 ≤ 65504 < 2^24，`floor(a/b) * b` 在 fp32 中精确，因此迭代结果与整数 GCD 完全一致。Fibonacci 最坏情形在 65504 以内只需要 23 次余数步，32 次迭代留有余量（见验证脚本输出）。

## 环境要求

* Linux（x86_64 或 aarch64），已安装 CANN 工具链（含 `ccec`），建议 CANN ≥ 7.0；
* Ascend 910B / 910_93（`dav-c220`）；其他芯片在编译时用 `-DCCE_ARCH=` 指定对应架构；
* 验证脚本需要 Python 3 与 numpy。

## 编译

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
./build.sh
```

或显式指定工具链与架构：

```bash
ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest ./build.sh --clean -DCCE_ARCH=dav-c220
```

构建产物在 `build_out/`：`op_host/libgcd123_host.so`（算子原型、推导与 tiling）和 `op_kernel/libgcd123_kernel.so`（设备侧 kernel）。`build/`、`build_out/` 均为编译产物，提交前应删除。

## 验证

无需 NPU 即可验证算法与映射：

```bash
python3 scripts/verify_gcd123.py
```

脚本逐行复刻 `op_host/gcd123.cpp` 的 tiling 决策和 `op_kernel/gcd123.cpp` 的段循环，覆盖：

1. 多组 4 维广播形状（等 shape、单侧广播、双向广播、末维广播、rank < 4），逐元素结果与 `numpy.gcd` 对拍；
2. `gcd(0,x)`、`gcd(0,0)` 等边界；
3. 0..1024 全部整数对、20 万组 65504 以内的大整数对的 fp32 欧几里得正确性；
4. tiling 不变量：`inner` 整除总元素数、前导维乘积等于块数、所有块的源偏移不越界、分核覆盖全部段。

在 NPU 上验证时，可把 `scripts/` 中的 Python 参考实现作为 golden，用 aclnn/PyTorch 调用算子逐元素对比。由于本题只要求生成工程，仓库内未附带依赖 torch_npu 的运行脚本。

## 已知限制

* 支持 rank ≤ 4；更高维或动态 shape 在 host 侧返回失败；
* 当某个输入在**最后一维**被广播（例如 `[2,3,4,1]` × `[2,3,1,5]`）时，`inner` 退化为 1，此时每个输出元素都需要一次搬运，结果正确但性能明显低于常规情形。后续可增加“单元素广播 + Duplicate 填充”的快速路径；
* 未实现双缓冲（Ping-Pong），整块处理完再写回，适合功能验证，性能调优不在本题要求内。

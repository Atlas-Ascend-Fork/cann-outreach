# Gcd123 Ascend C 算子（float16 / 4D broadcast）

基于 Ascend C 的 Kernel 直调工程：对两个 4 维 ND `float16` 张量逐元素求最大公约数（GCD），
支持标准 4 维 broadcast。

```text
out[n4, n3, n2, n1] = gcd(|self[b4, b3, b2, b1]|, |other[c4, c3, c2, c1]|)
```

## 1. 算子规格

| 项 | 说明 |
|---|---|
| 算子名称 | `gcd123`（kernel 入口 `gcd123_kernel`） |
| 输入 | `self`、`other`，均为 4 维 `float16`，Format `ND` |
| 输出 | `out`，4 维 `float16`，Format `ND` |
| Shape | `self`、`other` 满足 broadcast 关系；`out.shape = broadcast(self.shape, other.shape)` |
| 语义 | 输入按 float16 表示的非负整数解释：取绝对值后求 GCD，再写回 float16 |
| 边界 | `gcd(0, x) = gcd(x, 0) = |x|`，`gcd(0, 0) = 0`，负数取绝对值 |
| 支持域 | float16 可精确表示的整数（`0..2048`）；非整数输入按 float32 欧几里得语义处理，不在保证范围内 |
| 目标 SoC | Ascend910B / Atlas A2（`--npu-arch=dav-2201`） |
| 精度 | 支持域内整数结果与 golden 逐元素精确相等 |

## 2. 实现要点

### 2.1 广播：按“行”映射，不做逐元素 Gather

- 一行 = 输出最内维 `N1` 个连续元素；
- 总行数 `totalRows = outN4 * outN3 * outN2`，按 AI Core 均分；
- 对每个输出行 `(n4, n3, n2)`，输入行首偏移为：

```text
base = n4 * s4 + n3 * s3 + n2 * s2
```

其中输入维为 1 时对应 `s = 0`（广播），否则 `s` 为该维连续 stride。
如果输入最内维 `N1 == 1`，用 `Duplicate` 把该标量复制成一行；否则用 `DataCopyPad`
搬入整行。这样任意 4 维 broadcast 组合都退化为“整行搬入 + 行首偏移”，无需逐元素取数。

### 2.2 GCD：float32 向量化欧几里得 + 冻结标志

1. `Cast` float16 → float32，`Abs` 取绝对值；
2. 每轮计算 `q = floor(hi / max(lo, 1))`、`r = hi - q * lo`；
3. 用 `done = 1 - min(lo, 1)` 标记 `lo == 0` 的元素：
   - `hi_new = hi * done + lo * (1 - done)`
   - `lo_new = r * (1 - done)`
   已收敛元素被冻结，未收敛元素继续迭代；
4. 固定 32 轮（fp16 整数域最坏情况约 24 轮），最后 `Cast` float32 → float16。

该写法不需要 `Compare/Select`，也不使用 `GlobalTensor::GetValue/SetValue` 逐元素访问；
所有计算走向量通路，搬入搬出统一使用 `DataCopyPad`。

### 2.3 切分与 UB 预算

- 每个核按行切分，核内再按 `GCD123_TILE_LENGTH = 4096` 元素分块；
- 每块使用 3 个 half 缓冲（24KB）+ 6 个 float 缓冲（96KB）+ 单元素 staging（32B），
  合计约 120KB，低于 Ascend910B 单核 UB 预算；
- 行内尾块由 `DataCopyPad` 处理，允许非 32B 对齐的行宽和行首地址。

### 2.4 正确性优先的取舍

- 同步采用保守的 `PipeBarrier<PIPE_ALL>`（MTE2→V、V→MTE3、标量读 UB），
  优先保证 broadcast/尾块场景下的数据可见性；后续可改为 `TQue` 双缓冲或
  `SetFlag/WaitFlag` 事件同步以提升流水并行度。
- 当前按“输出行”搬入：`N1` 很小时每行一次 DMA，调用次数偏多；
  若后续追求吞吐，可把相邻多行合并成 2D `DataCopyPad`（`blockCount > 1`）。
- 本工程不使用 `GlobalTensor::GetValue/SetValue` 逐元素访问，所有输入输出
  都走 `DataCopyPad`，避免标量 GM 访问带来的数量级性能损失。

## 3. 目录结构

```text
gcd123/
├── CMakeLists.txt              # ASC + CXX 构建，生成 build/gcd123
├── build.sh                    # 编译 + 4 个广播用例 + 精度验证
├── README.md
├── op_kernel/
│   ├── gcd123_tiling.h         # host/kernel 共用 Tiling 结构体
│   └── gcd123_kernel.asc       # device kernel：广播行加载 + 向量 GCD
├── op_host/
│   ├── gcd123.asc              # host main：读 shape/data、算 tiling、启动 kernel、写回
│   └── data_utils.h            # 二进制文件读写
└── scripts/
    ├── gen_data.py             # 生成输入、shape_info.txt、golden、meta
    ├── golden.py               # NumPy golden（np.gcd + broadcast）
    ├── verify_result.py        # 设备输出 vs golden 精确比对
    └── cpu_ref_check.py        # 无 CANN/NPU 时的算法与广播映射自校验
```

## 4. 编译与运行（目标机：Linux + CANN + Ascend910B）

```bash
# 1) 加载 CANN 环境（二选一，按实际安装路径）
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# 或： source "${ASCEND_HOME_PATH}/set_env.sh"

# 2) 编译
cd gcd123
mkdir -p build && cd build
cmake ..
make -j"$(nproc)"
cd ..

# 3) 一键跑 4 个广播用例（编译 + 生成数据 + 运行 + 比对）
bash build.sh

# 复用已编译产物
bash build.sh --skip-build
```

`cmake` 会根据宿主架构选择 `$ASCEND_HOME_PATH/aarch64-linux` 或
`$ASCEND_HOME_PATH/x86_64-linux` 下的 ACL 头文件/库；目标 SoC 由
`--npu-arch=dav-2201` 指定（Ascend910B）。若目标机是 A5（dav-3510），
修改 `CMakeLists.txt` 中的该选项。

### 4.1 内置用例

| preset | self shape | other shape | out shape | 说明 |
|---|---|---|---|---|
| `same` | `[2,3,4,5]` | `[2,3,4,5]` | `[2,3,4,5]` | 同 shape |
| `scalar` | `[2,3,4,5]` | `[1,1,1,1]` | `[2,3,4,5]` | 标量广播 |
| `broadcast` | `[4,1,16,33]` | `[1,5,1,33]` | `[4,5,16,33]` | 多维广播 + 非对齐行宽 + 多 tile |
| `edge` | `[3,1,5,2]` | `[1,7,1,2]` | `[3,7,5,2]` | 含 0、1、2048、重复值 |

数据中固定注入 `0`、`1`、`2048`、重复值等边界；`scripts/cpu_ref_check.py`
另外覆盖负数绝对值与 `gcd(0,0)=0`。

## 5. 已验证 / 未验证边界

**已执行（CPU 侧，无 CANN/NPU）**

```bash
python3 scripts/cpu_ref_check.py
```

7 组 4D broadcast 用例全部通过，覆盖同 shape、标量广播、行/列广播、
大 shape 多 tile，以及 0/1/2048/负数边界；模拟结果与 NumPy `np.gcd` golden 精确相等。

**未执行（本机环境限制）**

- 本机为 Windows，未安装 CANN、无 bisheng/ccec、无 NPU，**未执行编译和上板**；
- 因此本仓库不声称“编译通过”“NPU 精度通过”，目标机需按第 4 节命令复跑
  `bash build.sh` 并保留真实日志。

## 6. 参考

- 工程骨架：`ascendc-direct-invoke-template` 的 `references/add_custom`
- Ascend C API：`Cast`、`Abs`、`Max/Min/Maxs/Mins`、`Div`、`Floor`、`Mul/Sub/Add`、
  `Duplicate`、`DataCopyPad`、`PipeBarrier`

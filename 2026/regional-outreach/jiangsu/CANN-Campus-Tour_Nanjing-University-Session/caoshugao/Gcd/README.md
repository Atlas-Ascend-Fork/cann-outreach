# gcd123 —— AscendC 自定义算子（求最大公约数）

## 1. 算子原型

| 项目 | 内容 |
| --- | --- |
| 算子类型名（OpType） | `Gcd123`（CANN 规范驼峰命名） |
| Kernel 入口函数名 | `gcd123`（= OpType 全小写，框架按此规则匹配） |
| 输入 | `self`：float16，Format=ND；`other`：float16，Format=ND |
| 输出 | `out`：float16，Format=ND |
| 形状 | 4 维 `[N4,N3,N2,N1]`；`self`/`other` 满足 broadcast 关系，`out.shape == broadcast(self.shape, other.shape)` |
| 芯片 | Ascend910B（Atlas A2），其它芯片改 `AddConfig` 即可 |

## 2. 计算语义

```
out[i] = gcd( toInt(self[selfIdx(i)]), toInt(other[otherIdx(i)]) )
```

1. `toInt`：float16 → int32，**向零截断**（`3.9→3`，`-3.9→-3`）；
2. 求 gcd 前先取绝对值，采用欧几里得算法：`gcd(0,x)=|x|`，`gcd(0,0)=0`；
3. `NaN / Inf / 超出 int32 范围` 的元素按 `0` 参与计算；
4. 结果按 float16 舍入写回 `out`；
5. float16 只能精确表示 `[0,2048]` 内的整数，超过 2048 的 gcd 结果会按最近偶数舍入（例如 `2100 → 2100`，`2101 → 2100`）。

> 说明：GCD 在数学上只对整数有定义，本算子按上面的约定把 float16 映射到整数域再计算，语义与 `tools/gcd123_ref.py` 完全一致，可逐元素比对。

## 3. 文件结构

```
gcd123/
├── op_host/
│   ├── gcd123.cpp              # OpDef 原型 + InferShape + InferDataType + Tiling
│   └── gcd123_tiling.h         # TilingData 定义（host/kernel 共用）
├── op_kernel/
│   └── gcd123.cpp              # AscendC kernel（广播寻址 + 欧几里得求 GCD）
├── scripts/
│   ├── gcd123.json             # 算子原型描述（msopgen 输入）
│   ├── gcd123_ref.py           # numpy 参考实现（与 kernel 语义逐项对齐）
│   └── check_logic.py          # 复刻 host stride + kernel 寻址逻辑做等价性校验
├── build.sh                    # 一键：msopgen 生成工程 -> 替换实现 -> 编译 -> 可选安装
├── CMakeLists.txt              # CMake 入口（等价于 build.sh）
└── README.md
```

## 4. 实现要点

### 4.1 广播寻址（核心）

host 侧把输入形状右对齐补成 4 维，并计算「输入在 4 维输出形状下」的累加步长，**长度为 1 的维度步长置 0**：

```
outShape = [2,3,4,5]
inShape  = [1,3,1,5]  ->  stride = [0, 5, 0, 1]
```

kernel 侧对每个输出线性下标反解 4 维坐标，用同一套 stride 折算源地址：

```
offset = Σ coord_d × stride_d     （广播维 stride=0，天然只取第 0 个元素）
```

这样**不需要为 broadcast 写多套分支**，`[N,1,M,1] × [1,K,1,L]` 之类任意合法组合都能正确取数。

### 4.2 多核切分

host 取 `GetCoreNumAiv()`，把输出元素总数按 `blockLength = ceil(total/coreNum)` 均分，
`usedCores = ceil(total/blockLength)` 后 `SetBlockDim(usedCores)`；kernel 用
`GetBlockIdx() * blockLength` 得到自己的区间，最后一个核处理余量。

### 4.3 为什么是标量实现

GCD 需要逐元素循环取模（向量单元没有整数除法/取模指令），广播场景本质是 gather，
因此本版本优先保证**正确性与可读性**：直接用 `GlobalTensor::GetValue/SetValue` 逐元素访问 GM。

性能优化方向（正确性不变，可后续演进）：

1. 无广播（三者形状一致）时走快路：`DataCopyPad` → `Cast(half→float)` → `Cast(float→int32)` →
   在 UB 上跑标量 GCD → `Cast(int32→float→half)` → `DataCopyPad` 回 GM，
   数据搬运走 MTE2/MTE3，比逐元素标量 ld/st 快 1~2 个数量级；
   注意 vector→scalar 读 UB 前要 `SetFlag<HardEvent::V_S>`，scalar 写 UB 后再 `SetFlag<HardEvent::S_V>`；
2. 广播场景按最后一维是否为 1 分成「连续拷贝 / Duplicate 填充」两类，用 `DataCopyExtParams`
   的 `blockCount + srcStride` 完成 2 维搬移，避免逐元素访问；
3. 内层维做尾块对齐，减少 `DataCopyPad` 调用次数。

## 5. 编译

### 5.1 前置条件

* 已安装 CANN（建议 8.0.RC1 及以上）与 Ascend910B 驱动/固件；
* `msopgen` 可用（一般在 `$ASCEND_HOME_PATH/bin` 或 `$ASCEND_HOME_PATH/python/site-packages/bin`）。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

### 5.2 一键编译（推荐）

```bash
cd gcd123
bash build.sh              # 只编译
bash build.sh --install    # 编译 + 安装自定义算子包（无写权限时用 sudo）
```

也可以走 CMake 入口（与 build.sh 等价）：

```bash
cd gcd123
cmake -S . -B build -DSOC_VERSION=Ascend910B1
cmake --build build                     # 生成工程 + 编译，产出 custom_opp_*.run
cmake --build build -t install_opp      # 可选：安装
```

默认 `SOC_VERSION=Ascend910B1`，其它芯片：

```bash
SOC_VERSION=Ascend310P3 bash build.sh
```

### 5.3 分步手工编译

```bash
# 1) 由算子原型 json 生成工程骨架
msopgen gen -i scripts/gcd123.json -c ai_core-Ascend910B1 -lan cpp -out ./gcd123_opp

# 2) 用本仓库实现替换生成的模板代码（生成的 op_host/op_kernel 是空实现）
rm -f ./gcd123_opp/op_host/*.cpp ./gcd123_opp/op_host/*.h
rm -f ./gcd123_opp/op_kernel/*.cpp ./gcd123_opp/op_kernel/*.h
cp op_host/gcd123.cpp op_host/gcd123_tiling.h ./gcd123_opp/op_host/
cp op_kernel/gcd123.cpp ./gcd123_opp/op_kernel/

# 3) 编译
cd ./gcd123_opp
bash build.sh

# 4) 产物与安装
ls build_out/custom_opp_*.run
./build_out/custom_opp_*.run --quiet
```

编译成功后，算子 so / kernel 会安装到 `${ASCEND_HOME_PATH}/opp/vendors/customize/`，
其中 `op_api/include/aclnn_gcd123.h` 即自动生成的 aclnn 接口：

```cpp
// 两段式调用
aclnnStatus aclnnGcd123GetWorkspaceSize(const aclTensor* self, const aclTensor* other,
                                        aclTensor* out, uint64_t* workspaceSize,
                                        aclOpExecutor** executor);
aclnnStatus aclnnGcd123(void* workspace, uint64_t workspaceSize,
                        aclOpExecutor* executor, aclrtStream stream);
```

## 6. 正确性验证（不需要 NPU）

```bash
python scripts/check_logic.py     # 198 组形状 × 3 种切分方式，期望输出「失败 0 组」
python scripts/gcd123_ref.py      # 打印一个 [1,4] × [3,1] 的广播样例
```

`check_logic.py` 用 Python 1:1 复刻 host 的 stride 计算和 kernel 的下标反解，
与 numpy 广播参考结果逐元素比对，可在上板前先排除广播寻址类错误。
上板后用 `aclnnGcd123` 跑随机用例，与 `gcd123_ref.py` 的结果做 `np.array_equal` 即可。

## 7. 注意事项

1. **OpType 大小写**：算子名按要求是 `gcd123`，但 CANN 的 OpType 约定首字母大写、
   且 TilingData 类名必须是 `<OpType>TilingData`，因此 OpType 写作 `Gcd123`，
   对外的 kernel 入口 / 编译产物名仍是 `gcd123`。若一定要 OpType 全小写，需同步改
   `gcd123.json` 的 `op`、`op_host` 中的类名与 `REGISTER_TILING_DATA_CLASS` 的第一个参数。
2. **芯片配置**：`op_host/gcd123.cpp` 末尾 `this->AICore().AddConfig("ascend910b")`，
   换芯片时改为 `ascend310p` / `ascend910_93` 等，并与 `SOC_VERSION` 保持一致。
3. **rank 限制**：按 4 维设计，`rank<4` 会在高位补 1；`rank>4` 时 InferShape 直接返回失败。
4. **元素规模**：kernel 用 int32 线性下标，输出元素总数需 `< 2^31`，超出时 Tiling 返回失败。
5. **编译环境**：本仓库在 Windows 上编写，`build.sh` 需在装有 CANN 的 Linux（aarch64/x86_64）
   环境执行；若在 Windows 编辑过脚本，请确认换行符为 LF（`dos2unix build.sh`）。

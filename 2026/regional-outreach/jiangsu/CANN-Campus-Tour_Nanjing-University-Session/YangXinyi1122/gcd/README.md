# gcd123 算子（AscendC 自定义算子工程）

求最大公约数（GCD）的 AscendC 自定义算子，支持 4 维 ND 格式 float16 张量与广播（Broadcast）。

## 1. 算子规格

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `gcd123` |
| 功能 | 求最大公约数 |
| 输入 | `self`：float16，ND，4 维 `[N4, N3, N2, N1]` |
| 输入 | `other`：float16，ND，4 维 `[N4, N3, N2, N1]`，与 `self` 满足 Broadcast 关系 |
| 输出 | `out`：float16，ND，4 维，Shape 为 `self` 与 `other` 广播后的 Shape |
| 开发框架 | AscendC（AI Core 向量核，`__aicore__`） |

### 1.1 GCD 语义（float16 输入）

`out = gcd( trunc(self), trunc(other) )`：

1. 输入 float16 先无损转为 float（half 是 float 的子集，转换无损）；
2. 取整数部分（向零截断）并取绝对值；
3. 按欧几里得算法求最大公约数；
4. 结果转回 float16 写出。

边界约定：

| 输入组合 | 输出 |
| --- | --- |
| `gcd(0, 0)` | `0` |
| `gcd(0, b)` / `gcd(b, 0)` | `|b|`（取整后） |
| 负数输入 | 取绝对值后计算 |
| NaN 输入 | 按 `0` 处理 |
| ±inf 输入 | 钳位到 float16 有限极值 `±65504` 后再取整 |

> 精度说明：float16 尾数 10 位，`[1024, 2048)` 区间内仅偶数可精确表示，
> `[2048, 65504]` 区间内间隔逐渐增大（最大 32）。因此大于 1023 的"整数"输入
> 可能本身就近似值，GCD 结果对应其最近可表示值；小整数（`|x| ≤ 1023`）完全精确。

### 1.2 Broadcast 规则

逐维判断（与 NumPy 一致，从最内维对齐）：

- 两维相等 → 输出维 = 该值；
- 其一为 1 → 输出维 = 另一值，该输入沿此维复制（源坐标折叠为 0）；
- 否则 → Tiling / Shape 推断阶段报错（`GRAPH_FAILED`）。

## 2. 目录结构

```
gcd/
├── CMakeLists.txt               # 顶层构建（参考实现）
├── build.sh                     # 构建脚本
├── README.md
├── gcd123_math.h                # 共享核心逻辑（纯 C++，Kernel/Host/测试三方共用）
│                                #   - Gcd123TilingData：tiling 布局（13 × uint32_t）
│                                #   - Gcd123ScalarGcd / Gcd123Sanitize / Gcd123GcdValue
│                                #   - Gcd123MapIndex / Gcd123BroadcastDim（broadcast 映射）
├── op_kernel/
│   ├── CMakeLists.txt
│   ├── gcd123_tiling.h          # Kernel 侧 tiling 读取宏 GET_GCD123_TILING_DATA
│   └── gcd123_kernel.cpp        # 核函数 gcd123 + KernelGcd123 类 + gcd123_do 直调封装
├── op_host/
│   ├── CMakeLists.txt
│   ├── gcd123_tiling.h          # Host 侧 TilingData 注册（BEGIN_TILING_DATA_DEF + REGISTER）
│   └── gcd123.cpp               # TilingFunc + InferShape + InferDataType + OpDef 注册
└── test/
    ├── CMakeLists.txt
    ├── gcd123_logic_test.cpp    # 纯 C++ 逻辑测试（无 CANN 依赖）
    └── kernel/
        └── gcd123_kernel_test.cpp  # Kernel 单元测试（需 CANN 环境）
```

## 3. 设计说明

### 3.1 核函数（op_kernel/gcd123_kernel.cpp）

```
extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other,
                                             GM_ADDR out, GM_ADDR workspace,
                                             GM_ADDR tiling);
```

参数顺序为框架约定：输入 → 输出 → workspace → tiling。

`KernelGcd123` 类采用标准 `Init / Process` 两段式：

- **Init**：用 `GlobalTensor<half>::SetGlobalBuffer` 绑定 GM 上的 self/other/out 张量视图，
  缓存 tiling 数据；
- **Process**：
  1. **多核切分**：按 `AscendC::GetBlockNum()` 将输出张量线性区间均分到各核
     （余数核各多分 1 个元素），核间数据无重叠、无依赖；
  2. **broadcast 映射**：对每个输出元素，由输出线性下标反解 4 维坐标
     （`Gcd123MapIndex`），再映射到 self/other 的源下标（输入维为 1 时坐标折叠为 0）；
  3. **计算**：`half → float → 取整/去符号/NaN/inf 规整 → 欧几里得 GCD → half`。

**为什么用 `GlobalTensor` 标量读写（GetValue/SetValue）而不是 DataCopy 向量搬运？**

- GCD 的 broadcast 源下标是逐元素、数据无关但**非连续**的（任意维折叠），
  DataCopy 要求搬运的 GM 段 32B 对齐且长度对齐，逐行/逐块处理需要处理大量
  非对齐边界（DataCopyPad）与常量维展开（Duplicate），复杂度和出错面都大；
- 标量 GM 访问经 DataCache（64B 缓存行），顺序访问时硬件预取友好，
  且**任意地址、任意对齐安全**，代码简单、正确性容易证明；
- 本算子是练习型算子，正确性与可维护性优先。

### 3.2 向量化升级路径（性能优化方向）

若需更高吞吐，可将 Process 升级为向量流水：

1. Tiling 阶段按核切分对齐到 32B（16 个 half）块，处理头尾非对齐残余；
2. 输入侧：非广播维 DataCopy 行块入 UB；广播维（输入维为 1）用 `Duplicate` 展开；
   非对齐行首尾用 `DataCopyPad`；
3. 计算侧：`Cast<float>`（half→float）→ `Abs` → 固定上限的 Fmod 迭代
   （`Gts` 生成 `b > 0` mask + `Select` 做数据无关的收敛选择，Atlas A2/A3 支持
   float 向量 Fmod，需按 `GetFmodMaxMinTmpSize` 预留临时空间）→ `Cast<half>`；
4. 输出侧：32B 对齐块 DataCopy 出 GM，残余标量写出；
5. 配 `TPipe + TQue`（VECIN/VECOUT/VECCALC）做 CopyIn/Compute/CopyOut 三级流水。

注意 Atlas A2/A3 **没有 int32 向量整除**，故向量域 GCD 需走 float 域 Fmod
（`Fmod(x, y) = x - Trunc(x/y)*y`，对可精确表示的整数输入结果精确）。

### 3.3 TilingData 布局（gcd123_math.h）

Host（`BEGIN_TILING_DATA_DEF` 注册）与 Kernel（POD 逐字段读取）严格同构：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| outSize | uint32_t | 输出总元素数 |
| outN1..outN4 | uint32_t × 4 | 输出各维（N1 最内维） |
| selfN1..selfN4 | uint32_t × 4 | self 各维 |
| otherN1..otherN4 | uint32_t × 4 | other 各维 |

共 13 × 4 = 52 字节，无填充；`test/gcd123_logic_test.cpp` 用 `static_assert` +
偏移断言守护布局。

### 3.4 Host 侧（op_host/gcd123.cpp）

- `optiling::TilingFunc`：读入 4 维 shape → 逐维 broadcast 校验 → 计算输出 shape/
  总元素数（uint64 防溢出）→ 序列化 TilingData → `SetBlockDim` → workspace 置 0；
- `ge::InferShape`：输出 shape = 两输入 4 维 broadcast shape；
- `ge::InferDataType`：输出 float16；
- `ops::gcd123 : OpDef`：注册输入/输出（名称 self/other/out、float16、ND），
  绑定推断函数与 TilingFunc，`OP_ADD(gcd123)` 完成算子原型注册。

## 4. 构建与测试

### 4.1 纯 C++ 逻辑测试（任何环境，无 CANN 依赖）

```bash
g++ -std=c++11 -O2 -o gcd123_logic_test test/gcd123_logic_test.cpp
./gcd123_logic_test
```

覆盖：TilingData 布局断言、Sanitize（NaN/±inf）、GCD 全量交叉验证
（[-50,50]×[-50,50] 对比暴力实现）、float 域单元素语义、broadcast 映射
坐标一致性全量 sweep（self/other 每维 {1,2,3} 共 6561 组 shape × 逐元素验证）。

### 4.2 完整算子构建（Linux + CANN）

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
./build.sh
```

**推荐流程**：用 `msOpGen` 生成自定义算子工程骨架（算子名 `gcd123`、
2 输入 1 输出、float16、ND），然后将本工程的 `op_kernel/`、`op_host/`、
`test/` 内容替换进骨架对应目录，按 CANN 标准流程构建：

```bash
mkdir build && cd build
cmake ..
make -j
```

> 本仓库的 CMakeLists 为参考实现：ccec 编译参数与 host 库链接项随 CANN 版本、
> 目标芯片而异，正式接入时以 msOpGen 生成的骨架为准。
> CANN 9.x 中 `GetOriginShape()` 更名为 `GetStorageShape()`，若编译报该符号
> 不存在，替换 `op_host/gcd123.cpp` 中对应调用即可。

### 4.3 Kernel 单元测试（CANN 环境）

`test/kernel/gcd123_kernel_test.cpp` 使用 ACL 申请设备内存、调用
`gcd123_do`（kernel 直调）并与 Host 参考实现逐元素比对，覆盖：

- 无广播 `[2,3,4,5]`；
- 最外维广播 `self [1,3,4,5]` vs `other [2,3,4,5]`；
- 标量式广播 `self [1,1,1,1]` vs `other [2,3,4,5]`；
- 双端混合广播 `self [2,1,4,1]` vs `other [2,3,4,5]`；
- 全零（`gcd(0,0)=0`）、含 0 与负数。

测试数据取 `[-2048, 2048]` 内整数（float16 精确表示），期望值由独立的
暴力 GCD 参考实现计算。

## 5. 已知限制

1. **固定 4 维**：按需求仅支持 4 维输入；如需 1~4 维兼容，可在 TilingFunc 与
   InferShape 中将低维 shape 前补 1（kernel 侧逻辑无需修改）；
2. **uint32 元素数上限**：输出总元素数 > `UINT32_MAX` 时 Tiling 失败；
3. **多核并行度**：`BLOCK_DIM` 默认为 1（与官方样例一致），kernel 已支持任意核数
   自动切分，可按芯片 AI Core 数调大；
4. **精度**：见 1.1 精度说明（float16 固有精度限制，非实现问题）。
